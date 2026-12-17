/// Qwen model implementation with Qwen-specific parameters.
module intuit.provider.qwen.model;

import intuit.model;
import intuit.response;
import intuit.tool;

import std.algorithm.searching : canFind, skipOver, startsWith;
import std.conv : to;
import std.format : format;
import std.json : JSONType, JSONValue, parseJSON;
import std.string : indexOf, strip;

/// Qwen-compatible model with XML tool-call extraction fallback.
class QwenModelConfig : ModelConfig
{
    /// Whether thinking is enabled.
    bool enableThinking = true;
    /// Top-k sampling value.
    long topK = -1;
    /// Chat template keyword arguments.
    JSONValue chatTemplateKwargs;
    /// Multimodal processor keyword arguments.
    JSONValue mmProcessorKwargs;
    /// Thinking budget.
    long thinkingBudget = -1;
    /// Embedding encoding format.
    string encodingFormat = "float";
    /// Embedding dimensions.
    long dimensions = 0;

    /**
     * Constructs a QwenModelConfig.
     *
     * Params:
     *  name = The model name.
     */
    this(string name)
    {
        super(name);
    }

    /**
     * Builds the completions request payload including Qwen-specific parameters.
     *
     * Params:
     *  input = The input messages or raw content.
     *  tools = Registered tools to include.
     *
     * Returns:
     *  The JSON payload for the completions endpoint.
     */
    override JSONValue buildCompletionPayload(JSONValue input, ToolRegistry tools = ToolRegistry.init)
    {
        JSONValue ret = super.buildCompletionPayload(input, tools);

        if (topK >= 0)
            ret["top_k"] = JSONValue(topK);
        if (thinkingBudget >= 0)
            ret["thinking_budget"] = JSONValue(thinkingBudget);
        if (!chatTemplateKwargs.isNull)
            ret["chat_template_kwargs"] = chatTemplateKwargs;
        else if (!enableThinking)
            ret["enable_thinking"] = JSONValue(false);
        if (!mmProcessorKwargs.isNull)
            ret["mm_processor_kwargs"] = mmProcessorKwargs;

        return ret;
    }

    /**
     * Builds the embeddings request payload from configured parameters.
     *
     * Params:
     *  input = The input data to embed.
     *
     * Returns:
     *  The JSON payload for the embeddings endpoint.
     */
    override JSONValue buildEmbeddingPayload(JSONValue input)
    {
        JSONValue ret = super.buildEmbeddingPayload(input);
        if (encodingFormat != "float")
            ret["encoding_format"] = JSONValue(encodingFormat);
        if (dimensions > 0)
            ret["dimensions"] = JSONValue(dimensions);
        return ret;
    }

    /**
     * Parses a raw completions JSON response into a Completion struct.
     *
     * Params:
     *  json = The raw JSON response.
     *
     * Returns:
     *  The parsed Completion.
     */
    override Completion parseCompletionResponse(JSONValue json)
    {
        Completion ret = super.parseCompletionResponse(json);
        foreach (ref choice; ret.choices)
        {
            if (choice.finishReason == FinishReason.Length || choice.finishReason == FinishReason.MaxTokens)
            {
                choice.toolCalls = null;
                continue;
            }
            if (choice.toolCalls.length == 0 && choice.text.length > 0)
                extractXMLToolCalls(choice);
        }
        return ret;
    }

private:
    /// Keep the original text unless the entire batch of calls is complete.
    static void extractXMLToolCalls(ref Choice choice)
    {
        string remaining = choice.text;
        string prose;
        ToolCall[] calls;
        while (true)
        {
            ptrdiff_t start = remaining.indexOf("<tool_call>");
            if (start < 0)
                break;

            prose ~= remaining[0..start];
            remaining = remaining[start + "<tool_call>".length..$];
            ptrdiff_t end = remaining.indexOf("</tool_call>");
            if (end < 0)
                return;

            string block = remaining[0..end].strip;
            remaining = remaining[end + "</tool_call>".length..$];
            if (block.startsWith("<function="))
            {
                while (block.length)
                {
                    ToolCall call;
                    if (!readFunction(block, call))
                        return;
                    call.id = generateToolCallId(calls.length);
                    calls ~= call;
                }
            }
            else
            {
                ToolCall call;
                if (!readJSONCall(block, call))
                    return;
                call.id = generateToolCallId(calls.length);
                calls ~= call;
            }
        }

        if (calls.length)
        {
            choice.toolCalls = calls;
            choice.text = (prose ~ remaining).strip;
        }
    }

    /// Reads one Qwen3-Coder function and its parameters.
    static bool readFunction(ref string block, out ToolCall call)
    {
        if (!block.skipOver("<function="))
            return false;
        ptrdiff_t end = block.indexOf('>');
        if (end < 0)
            return false;
        call.name = block[0..end].strip;
        if (!call.name.length || call.name.canFind('<'))
            return false;

        call.arguments = JSONValue.emptyObject;
        block = block[end + 1..$].strip;
        while (block.skipOver("<parameter="))
        {
            end = block.indexOf('>');
            if (end < 0)
                return false;
            string name = block[0..end].strip;
            if (!name.length || name.canFind('<'))
                return false;

            block = block[end + 1..$];
            end = block.indexOf("</parameter>");
            if (end < 0)
                return false;
            string value = block[0..end];
            if (value.canFind("<parameter=") || value.canFind("</function>"))
                return false;
            call.arguments[name] = tryConvertValue(value);
            block = block[end + "</parameter>".length..$].strip;
        }
        if (!block.skipOver("</function>"))
            return false;
        block = block.strip;
        return true;
    }

    /// Reads a Hermes-style JSON call.
    static bool readJSONCall(string block, out ToolCall call)
    {
        try
        {
            JSONValue json = parseJSON(block);
            if (json.type != JSONType.object)
                return false;
            if ("name" in json)
                call.name = json["name"].str;
            else if ("function" in json)
                call.name = json["function"].str;

            if ("arguments" in json)
                call.arguments = json["arguments"];
            else if ("parameters" in json)
                call.arguments = json["parameters"];
            else
                call.arguments = JSONValue.emptyObject;

            return call.name.length > 0 && call.arguments.type == JSONType.object;
        }
        catch (Exception)
            return false;
    }

    /// Generates a synthetic tool call ID for XML-extracted calls.
    static string generateToolCallId(size_t index)
    {
        return format("call_%016x", index);
    }

    /// Converts a string value to the most appropriate JSON type.
    static JSONValue tryConvertValue(string value)
    {
        string trimmed = value.strip;
        if (trimmed.length == 0)
            return JSONValue("");

        try
        {
            long num = trimmed.to!long;
            if (num.to!string == trimmed)
                return JSONValue(num);
        }
        catch (Exception) { }

        try
        {
            double num = trimmed.to!double;
            if (num.to!string == trimmed || (num.to!string~"f") == trimmed)
                return JSONValue(num);
        }
        catch (Exception) { }

        if (trimmed == "true" || trimmed == "True")
            return JSONValue(true);
        if (trimmed == "false" || trimmed == "False")
            return JSONValue(false);
        if (trimmed == "null" || trimmed == "None")
            return JSONValue(null);

        try
        {
            return parseJSON(trimmed);
        }
        catch (Exception) { }

        return JSONValue(trimmed);
    }
}
