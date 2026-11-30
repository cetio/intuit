/// HTTP transport for JSON requests and server-sent events.
// This is intended to be deprecated eventually since it's not great.
module intuit.provider.http;

import intuit.exception;
import intuit.provider.sse : EventStream;

import std.algorithm.comparison : min;
import std.algorithm.searching : findSplit, startsWith;
import std.conv : to;
import std.exception : assumeUnique;
import std.json : JSONValue, parseJSON;
import std.net.curl : CurlException, CurlOption, CurlTimeoutException, HTTP;
import std.string : strip;
import std.uni : icmp;
import core.time : MonoTime;

package(intuit):

/// Sends a JSON request and records the latency in the response.
JSONValue request(
    ref HTTP http,
    HTTP.Method method,
    string url,
    string[string] headers = null,
    JSONValue payload = JSONValue.init,
)
{
    MonoTime start = MonoTime.currTime;
    prepareRequest(http, method, url, headers, payload);

    char[] body;
    perform(http, url, (ubyte[] chunk) { body ~= cast(const(char)[])chunk; });
    string content = assumeUnique(body);
    JSONValue ret;
    try
        ret = parseJSON(content);
    catch (Exception)
        throw new MalformedResponseException("Endpoint returned invalid JSON.", content);

    long usecs = (MonoTime.currTime - start).total!"usecs";
    ret["latency"] = JSONValue(usecs / 1000.0f);
    return ret;
}

/// Posts a completion request and delivers each event on the calling thread.
void streamRequest(
    ref HTTP http,
    string url,
    string[string] headers,
    JSONValue payload,
    void delegate(string, string) onEvent,
)
{
    if (onEvent is null)
        throw new FormatException("Streaming requires an event callback.");

    prepareRequest(http, HTTP.Method.post, url, headers, payload, "text/event-stream");
    EventStream stream;
    bool started;
    perform(http, url, (ubyte[] chunk) {
        if (!started)
        {
            requireEventStream(http);
            started = true;
        }
        stream.feed(chunk, onEvent);
    });
    if (!started)
        requireEventStream(http);
}

private:

/// A null header map preserves headers already set on the client.
void prepareRequest(
    ref HTTP http,
    HTTP.Method method,
    string url,
    string[string] headers,
    JSONValue payload,
    string accept = null,
)
{
    http.url = url;
    http.method = method;
    if (headers !is null)
    {
        http.clearRequestHeaders();
        foreach (key, value; headers)
            if (accept is null || key.icmp("Accept") != 0)
                http.addRequestHeader(key, value);
    }
    if (accept !is null)
        http.addRequestHeader("Accept", accept);

    if (method == HTTP.Method.post || method == HTTP.Method.put || method == HTTP.Method.patch)
    {
        string body = payload.isNull ? null : payload.toString();
        http.contentLength = body.length;
        http.onSend = (void[] buffer) {
            size_t count = min(body.length, buffer.length);
            buffer[0..count] = cast(const(void)[])body[0..count];
            body = body[count..$];
            return count;
        };
    }
    else
        http.onSend = (void[] buffer) => 0;
}

/// Passes successful response chunks to the caller and retains HTTP error bodies.
void perform(ref HTTP http, string url, void delegate(ubyte[]) receive)
{
    char[] errorBody;
    Throwable callbackError;
    scope(exit)
    {
        http.onSend = (void[] buffer) => 0;
        http.onReceive = (ubyte[] chunk) => chunk.length;
    }

    http.onReceive = (ubyte[] chunk) {
        try
        {
            ushort status = http.statusLine.code;
            if (status >= 200 && status < 300)
                receive(chunk);
            else
                errorBody ~= cast(const(char)[])chunk;
            return chunk.length;
        }
        catch (Throwable error)
        {
            // Abort the write so the exception can be rethrown outside libcurl.
            callbackError = error;
            return size_t(0);
        }
    };

    try
    {
        http.handle.set(CurlOption.encoding, "");
        http.handle.set(CurlOption.http_content_decoding, 1L);
        http.perform();
    }
    catch (CurlTimeoutException error)
        throw new RequestTimeoutException(http.method.to!string, url, error.msg);
    catch (CurlException error)
    {
        if (callbackError !is null)
            throw callbackError;
        throw new TransportException(http.method.to!string, url, error.msg);
    }
    if (callbackError !is null)
        throw callbackError;

    HTTP.StatusLine status = http.statusLine;
    if (status.code >= 200 && status.code < 300)
        return;

    string method = http.method.to!string;
    string content = assumeUnique(errorBody);
    if (status.code == 401 || status.code == 403)
        throw new AuthException(method, url, status.code, status.reason, content);
    if (status.code == 429)
        throw new RateLimitException(method, url, status.code, status.reason, content);
    throw new EndpointException(method, url, status.code, status.reason, content);
}

void requireEventStream(ref HTTP http)
{
    string[string] headers = http.responseHeaders;
    string value = headers.get("content-type", null);
    if (value is null)
    {
        // Phobos uses the entire line as the key for headers without a space after the colon.
        foreach (key; headers.byKey)
            if (key.startsWith("content-type:"))
            {
                value = key["content-type:".length..$];
                break;
            }
    }
    if (value.findSplit(";")[0].strip.icmp("text/event-stream") != 0)
        throw new MalformedResponseException("Expected text/event-stream. Received Content-Type '"~value~"'.");
}
