/// Incremental framing for server-sent events.
module intuit.provider.sse;

import std.algorithm.searching : skipOver;
import std.array : Appender;
import std.string : indexOf;

package struct EventStream
{
private:
    Appender!(char[]) partialLine;
    Appender!(char[]) eventData;
    string name;
    bool firstLine = true;
    bool afterCR;

public:
    /// Delivers each complete event. Retains an unfinished line across reads.
    void feed(const(ubyte)[] chunk, void delegate(string, string) onEvent)
    {
        const(char)[] text = cast(const(char)[])chunk;
        size_t start;
        foreach (i, ch; chunk)
        {
            if (ch == '\r' || ch == '\n')
            {
                if (ch == '\r' || !afterCR)
                    readLine(text[start..i], onEvent);
                start = i + 1;
            }
            afterCR = ch == '\r';
        }
        if (start < text.length)
            partialLine.put(text[start..$]);
    }

private:
    void readLine(const(char)[] line, void delegate(string, string) onEvent)
    {
        if (partialLine.data.length)
        {
            partialLine.put(line);
            line = partialLine.data;
        }
        scope(exit)
            partialLine.clear();

        if (firstLine)
        {
            line.skipOver("\uFEFF");
            firstLine = false;
        }

        if (line.length == 0)
        {
            if (eventData.data.length)
                onEvent(name.length ? name : "message", eventData.data[0..$-1].idup);
            name = null;
            eventData.clear();
            return;
        }

        ptrdiff_t colon = line.indexOf(':');
        const(char)[] value;
        if (colon >= 0)
        {
            value = line[colon + 1..$];
            value.skipOver(" ");
            line = line[0..colon];
        }
        if (line == "event")
            name = value.idup;
        else if (line == "data")
        {
            eventData.put(value);
            eventData.put('\n');
        }
    }
}

version(unittest)
{
    import unit_threaded : Name;

    @Name("SSE framing is independent of byte boundaries")
    unittest
    {
        import std.algorithm.comparison : min;

        string input = "\uFEFFevent: answer\r\ndata:  café \rdata: 雪\n\r\n: ping\n\ndata\n\ndata: partial";
        foreach (width; 1..input.length + 1)
        {
            EventStream stream;
            string[] events;
            string[] values;
            for (size_t start; start < input.length; start += width)
            {
                const(ubyte)[] bytes = cast(const(ubyte)[])input[start..min(start + width, input.length)];
                stream.feed(bytes, (string event, string data) {
                    events ~= event;
                    values ~= data;
                });
            }
            assert(events == ["answer", "message"]);
            assert(values == [" café \n雪", ""]);
        }
    }
}
