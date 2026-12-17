module tests.provider.stream;

import intuit;
import tests.http;
import unit_threaded;

import core.sync.semaphore : Semaphore;
import core.thread : Thread;
import core.time : msecs, seconds;
import std.algorithm.searching : canFind;
import std.exception : collectException;
import std.json : JSONValue, parseJSON;
import std.socket : Socket;
import std.string : endsWith, indexOf, startsWith;

private enum eventHeaders = "HTTP/1.1 200 OK\r\nContent-Type:text/event-stream\r\nConnection: close\r\n\r\n";

@Name("Streaming delivers events before the server finishes and retains event strings")
unittest
{
    Semaphore received = new Semaphore();
    bool acknowledged;
    string[] events;
    string[] values;
    Thread caller = Thread.getThis();

    withServer((string url) {
        OpenAI endpoint = new OpenAI(url);
        streamCompletions(endpoint, "model", "hello", (string event, string data) {
            assert(Thread.getThis() is caller);
            events ~= event;
            values ~= data;
            if (values.length == 1)
                received.notify();
        });
    }, (Socket connection) {
        readRequest(connection);
        sendAll(connection, eventHeaders~"\uFEFF: heartbeat\r\nevent: delta\rdata:  café \r\ndata: more\r\n\r");
        acknowledged = received.wait(2.seconds);
        sendAll(connection, "\nevent: discarded\n\ndata\n\nevent: error\ndata: {}\n\ndata: [DONE]\n\ndata: unfinished\n");
    });
    acknowledged.should == true;
    events.should == ["delta", "message", "error", "message"];
    values.should == [" café \nmore", "", "{}", "[DONE]"];
}

@Name("Streaming accepts compressed events and preserves callback exceptions across client reuse")
unittest
{
    Exception failure = new Exception("stop reading");
    OpenAI endpoint = new OpenAI("http://localhost");
    size_t calls;
    withServer("data: one\n\ndata: two\n\n", (string url) {
        endpoint.url = url;
        Exception error = streamCompletions(endpoint, "model", "hello", (string event, string data) {
            calls++;
            data.should == "one";
            throw failure;
        }).collectException;
        (error is failure).should == true;
    }, encoding: "gzip", mediaType: "Text/Event-Stream; charset=UTF-8");
    calls.should == 1;

    withServer(`{"choices":[{"message":{"content":"ok"}}]}`, (string url) {
        endpoint.url = url;
        completions(endpoint, "model", "hello").text.should == "ok";
    });
}

@Name("Streaming distinguishes HTTP failures, wrong content types, and a timeout after delivery")
unittest
{
    size_t calls;
    void delegate(string, string) callback = (event, data) { calls++; };
    withServer("rate limited", (string url) {
        RateLimitException error = streamCompletions(new OpenAI(url), "model", "hello", callback)
            .collectException!RateLimitException;
        assert(error !is null);
        error.content.should == "rate limited";
    }, encoding: "gzip", status: "429 Too Many Requests");
    withServer("{}", (string url) {
        streamCompletions(new OpenAI(url), "model", "hello", callback).shouldThrow!MalformedResponseException;
    });
    calls.should == 0;

    withServer((string url) {
        OpenAI endpoint = new OpenAI(url);
        endpoint.operationTimeout(300.msecs);
        streamCompletions(endpoint, "model", "hello", callback).shouldThrow!RequestTimeoutException;
    }, (Socket connection) {
        readRequest(connection);
        sendAll(connection, eventHeaders~"data: first\n\n");
        Thread.sleep(500.msecs);
    });
    calls.should == 1;
}

@Name("Streaming rejects missing callbacks, unset models, and unsupported chat routes")
unittest
{
    void delegate(string, string) callback = (event, data) {};
    string url = "http://127.0.0.1:1";
    streamCompletions(new OpenAI(url), "model", "hello", null).shouldThrow!FormatException;
    streamCompletions(new OpenRouter(null, url), null).shouldThrow!FormatException;
    streamCompletions(new OpenRouter(null, url), callback).shouldThrow!Exception.msg.should == "Router has no active model set.";
    streamCompletions(new TypeSafe(url), "model", "hello", callback).shouldThrow!EndpointException;
    new LiteLLM(url)._streamCompletions(JSONValue.init, callback)
        .shouldThrow!Exception.msg.should == "LiteLLM router currently only supports catalog access.";
    new ModelsDev(url)._streamCompletions(JSONValue.init, callback)
        .shouldThrow!Exception.msg.should == "models.dev router currently only supports catalog access.";
    new Zen(null, url)._streamCompletions(parseJSON(`{"model":"gpt-test"}`), callback)
        .shouldThrow!EndpointException;
}

@Name("Endpoint streaming uses the same route, payload, tools, and history as buffered completions")
unittest
{
    compareRequests("/v1/chat/completions", ["Authorization: Bearer key"], (string url) {
        exerciseEndpoint(new OpenAI(url, "key"));
    });
    compareRequests("/v1/chat/completions", ["Authorization: Bearer key"], (string url) {
        exerciseEndpoint(new Qwen(url, "key"));
    });
    compareRequests("/v1/messages", ["x-api-key: key", "anthropic-version: 2023-06-01"], (string url) {
        exerciseEndpoint(new Claude(url, "key"));
    });
}

@Name("Router streaming preserves OpenRouter decoration and both Zen routes")
unittest
{
    compareRequests("/api/v1/chat/completions", ["Authorization: Bearer key", "X-OpenRouter-Title: fixture"],
        (string url) {
            OpenRouter router = new OpenRouter("key", url);
            router.title = "fixture";
            router.transforms = ["middle-out"];
            router.config("model").params = parseJSON(`{"reasoning":{"exclude":true,"effort":"low"}}`);
            router.includeReasoning = true;
            exerciseRouter(router, "model");
            router.config().params["reasoning"]["exclude"].boolean.should == true;
        }, catalog: true);
    compareRequests("/zen/v1/chat/completions", ["Authorization: Bearer key"], (string url) {
        exerciseRouter(new Zen("key", url), "qwen3-coder");
    }, catalog: true);
    compareRequests("/zen/v1/messages", ["Authorization: Bearer key", "anthropic-version: 2023-06-01"],
        (string url) {
            exerciseRouter(new Zen("key", url), "claude-test");
        }, catalog: true);
}

private:

size_t executions;

string lookup()
{
    executions++;
    return "result";
}

void prepare(ref Context context, ref ToolRegistry tools)
{
    executions = 0;
    tools.add!lookup();
    context.toolPolicy.allow("lookup");
    context.user("hello");
    Completion previous;
    Choice choice;
    choice.raw = parseJSON(`{"content":[{"type":"thinking","thinking":"thought","signature":"sig"}]}`);
    previous.choices = [choice];
    context.assistant(previous);
    context.user("continue");
}

void exerciseEndpoint(IEndpoint endpoint)
{
    Context context;
    prepare(context, endpoint.tools);
    JSONValue history = context.toJSON(true);
    string[] values;
    streamCompletions(endpoint, "model", context, (string event, string data) { values ~= data; });
    context.toJSON(true).should == history;
    executions.should == 0;
    values.length.should == 1;
    completions(endpoint, "model", context, 0);
}

void exerciseRouter(IRouter router, string model)
{
    router.operationTimeout = 5.seconds;
    router.active(model);
    prepare(router.context, router.tools);
    JSONValue history = router.context.toJSON(true);
    string[] values;
    streamCompletions(router, (string event, string data) { values ~= data; });
    router.context.toJSON(true).should == history;
    executions.should == 0;
    values.length.should == 1;
    completions(router, 0);
}

void compareRequests(string path, string[] headers, scope void delegate(string) run, bool catalog = false)
{
    string[] requests;
    withServer(run, (Socket connection) {
        string request = readRequest(connection);
        if (request.startsWith("GET "))
        {
            sendAll(connection, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{}");
            return;
        }

        requests ~= request;
        if (requests.length == 1)
        {
            string data = path.endsWith("/messages")
                ? "event: content_block_start\ndata: "~
                    `{"type":"content_block_start","content_block":{"type":"tool_use","name":"lookup"}}`
                : "data: "~`{"choices":[{"delta":{"tool_calls":[{"function":{"name":"lookup","arguments":"{}"}}]}}]}`;
            sendAll(connection, eventHeaders~data~"\n\n");
        }
        else
            sendAll(connection, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"~
                `{"choices":[{"message":{"content":"ok"}}],"content":[{"type":"text","text":"ok"}]}`);
    }, catalog ? 3 : 2);

    requests.length.should == 2;
    foreach (request; requests)
    {
        request.startsWith("POST "~path~" HTTP/").should == true;
        foreach (header; headers)
            request.canFind("\r\n"~header~"\r\n").should == true;
    }
    requests[0].canFind("Accept: text/event-stream").should == true;
    requests[1].canFind("Accept: text/event-stream").should == false;

    JSONValue payload = parseJSON(requests[0][requests[0].indexOf("\r\n\r\n") + 4..$]);
    payload["stream"].boolean.should == true;
    payload.object.remove("stream");
    JSONValue buffered = parseJSON(requests[1][requests[1].indexOf("\r\n\r\n") + 4..$]);
    payload.should == buffered;
    payload["tools"].array.length.should == 1;
    if (path.endsWith("/messages"))
        payload["messages"][1]["content"][0]["signature"].str.should == "sig";
    if (path.startsWith("/api/"))
    {
        payload["transforms"][0].str.should == "middle-out";
        payload["reasoning"]["exclude"].boolean.should == false;
        payload["reasoning"]["effort"].str.should == "low";
    }
}
