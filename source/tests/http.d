/// Loopback HTTP fixtures for provider and router tests.
module tests.http;

import core.thread : Thread;
import core.time : Duration, MonoTime, seconds;
import std.conv : to;
import std.socket : InternetAddress, Socket, SocketOption, SocketOptionLevel, SocketSet, TcpSocket;
import std.string : indexOf, splitLines, strip;
import std.uni : icmp;
import std.zlib : Compress, HeaderFormat;

void withServer(
    string response,
    scope void delegate(string) request,
    Duration delay = Duration.zero,
    size_t count = 1,
    string encoding = null,
    string status = "200 OK",
    string mediaType = "application/json",
)
{
    if (encoding.length > 0)
    {
        Compress compressor = new Compress(encoding == "gzip" ? HeaderFormat.gzip : HeaderFormat.deflate);
        response = cast(string)(compressor.compress(response)~compressor.flush());
    }

    withServer(request, (Socket connection) {
        if (delay > Duration.zero)
            Thread.sleep(delay);
        if (response is null)
            return;

        readRequest(connection);
        string reply = "HTTP/1.1 "~status~"\r\nContent-Type: "~mediaType
            ~"\r\nContent-Length: "~response.length.to!string~"\r\nConnection: close\r\n";
        if (encoding.length > 0)
            reply ~= "Content-Encoding: "~encoding~"\r\n";
        sendAll(connection, reply~"\r\n"~response);
    }, count);
}

void withServer(scope void delegate(string) request, void delegate(Socket) respond, size_t count = 1)
{
    TcpSocket listener = new TcpSocket();
    listener.bind(new InternetAddress("127.0.0.1", 0));
    listener.listen(cast(int)count);
    scope(exit)
        listener.close();

    Thread server = new Thread(delegate void() {
        foreach (i; 0..count)
        {
            MonoTime deadline = MonoTime.currTime + 3.seconds;
            int result;
            do
            {
                Duration remaining = deadline - MonoTime.currTime;
                if (remaining <= Duration.zero)
                    break;
                SocketSet ready = new SocketSet();
                ready.add(listener);
                result = Socket.select(ready, null, null, remaining);
            }
            while (result == -1); // Interrupted while waiting for the client.
            assert(result == 1, "Missing fixture request.");
            Socket connection = listener.accept();
            scope(exit)
                connection.close();
            connection.setOption(SocketOptionLevel.SOCKET, SocketOption.RCVTIMEO, 3.seconds);
            respond(connection);
        }
    });
    server.start();
    scope(exit)
        server.join();

    request("http://127.0.0.1:"~(cast(InternetAddress)listener.localAddress).port.to!string);
}

string readRequest(Socket connection)
{
    char[8192] buffer;
    size_t received;
    size_t expected = size_t.max;
    while (received < expected)
    {
        ptrdiff_t count = connection.receive(buffer[received..$]);
        assert(count > 0, "Incomplete fixture request.");
        received += count;
        if (expected == size_t.max)
        {
            const(char)[] request = buffer[0..received];
            ptrdiff_t end = request.indexOf("\r\n\r\n");
            if (end < 0)
                continue;

            expected = end + 4;
            foreach (line; request[0..end].splitLines())
            {
                ptrdiff_t separator = line.indexOf(':');
                if (separator >= 0 && line[0..separator].icmp("Content-Length") == 0)
                    expected += line[separator + 1..$].strip.to!size_t;
            }
        }
    }
    return buffer[0..received].idup;
}

void sendAll(Socket connection, string data)
{
    while (data.length > 0)
    {
        ptrdiff_t count = connection.send(data);
        assert(count > 0, "Failed to send fixture response.");
        data = data[count..$];
    }
}
