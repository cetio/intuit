/// Anthropic Claude model implementation with Messages API parameters.
module intuit.provider.claude.model;

import intuit.context : Context, AssistantMessage, ToolMessage;
import intuit.exception : EndpointException, FormatException;
import intuit.json : fromJSON;
import intuit.model;
import intuit.response;
import intuit.tool;

import std.algorithm.searching : canFind;
import std.conv : to;
import std.json : JSONValue, JSONType, parseJSON;
import std.math : isNaN;
import std.string : toLower;

/// Anthropic Claude model with Messages API parameters.
class ClaudeModelConfig : ModelConfig
{
    /// Top-k sampling parameter.
    long topK = -1;
    /// Stop sequences.
    string[] stopSequences;
    /// System prompt.
    string system;
    /// Thinking budget in tokens.
    long thinkingBudget = -1;

    /**
     * Constructs a ClaudeModelConfig.
     *
     * Params:
     *  name = The model name.
     */
    this(string name)
    {
        super(name);
    }

    /// Preserves native assistant blocks and tool execution errors from the context.
    override JSONValue buildCompletionPayload(ref Context context, ToolRegistry tools = ToolRegistry.init)
    {
        JSONValue[] messages;
        foreach (message; context.messages)
        {
            if (auto assistant = cast(AssistantMessage)message)
            {
                JSONValue raw = assistant.raw;
                if (raw.type == JSONType.object && "content" in raw && raw["content"].type == JSONType.array)
                {
                    messages ~= JSONValue(["role": JSONValue("assistant"), "content": raw["content"]]);
                    continue;
                }
            }

            JSONValue msg = message.toJSON();
            if (auto result = cast(ToolMessage)message)
            {
                if (result.isError)
                    msg["is_error"] = JSONValue(true);
            }
            messages ~= msg;
        }
        return buildCompletionPayload(JSONValue(messages), tools);
    }

    /**
     * Builds the completions request payload for Claude Messages API.
     *
     * Params:
     *  input = The input messages or raw content.
     *  tools = Registered tools to include.
     *
     * Returns:
     *  The JSON payload for the messages endpoint.
     */
    override JSONValue buildCompletionPayload(JSONValue input, ToolRegistry tools = ToolRegistry.init)
    {
        JSONValue ret = JSONValue.emptyObject;
        ret["model"] = JSONValue(name);

        if (maxTokens >= 0)
            ret["max_tokens"] = JSONValue(maxTokens);
        if (!isNaN(temperature))
            ret["temperature"] = JSONValue(temperature);
        if (!isNaN(topP))
            ret["top_p"] = JSONValue(topP);
        if (topK >= 0)
            ret["top_k"] = JSONValue(topK);
        if (stopSequences.length > 0)
        {
            JSONValue stops = JSONValue.emptyArray;
            foreach (seq; stopSequences)
                stops.array ~= JSONValue(seq);
            ret["stop_sequences"] = stops;
        }
        if (thinkingBudget >= 0)
        {
            JSONValue thinking = JSONValue.emptyObject;
            thinking["type"] = JSONValue("enabled");
            thinking["budget_tokens"] = JSONValue(thinkingBudget);
            ret["thinking"] = thinking;
        }
        if (!responseSchema.isNull)
        {
            JSONValue outputConfig = JSONValue.emptyObject;
            JSONValue format = JSONValue.emptyObject;
            format["type"] = JSONValue("json_schema");
            format["schema"] = responseSchema["json_schema"]["schema"];
            outputConfig["format"] = format;
            ret["output_config"] = outputConfig;
        }
        if (!toolConfig.isNull)
        {
            JSONValue toolChoice = toolConfig;
            if (toolConfig.type == JSONType.string)
            {
                toolChoice = JSONValue.emptyObject;
                toolChoice["type"] = JSONValue(
                    toolConfig.str == "required" ? "any" : toolConfig.str
                );
            }
            else if (toolConfig.type == JSONType.object && "function" in toolConfig)
            {
                toolChoice = JSONValue.emptyObject;
                toolChoice["type"] = JSONValue("tool");
                toolChoice["name"] = toolConfig["function"]["name"];
            }
            ret["tool_choice"] = toolChoice;
        }

        Tool[] toolList = tools.list();
        if (toolList.length > 0)
        {
            JSONValue toolsArray = JSONValue.emptyArray;
            foreach (tool; toolList)
            {
                JSONValue toolObj = JSONValue.emptyObject;
                toolObj["name"] = JSONValue(tool.name);
                if (tool.description.length > 0)
                    toolObj["description"] = JSONValue(tool.description);
                toolObj["input_schema"] = tool.schema;
                toolsArray.array ~= toolObj;
            }
            ret["tools"] = toolsArray;
        }

        string systemPrompt = system;

        ret["messages"] = buildMessages(input, systemPrompt);

        if (systemPrompt.length > 0)
            ret["system"] = JSONValue(systemPrompt);

        return ret;
    }

    private static JSONValue buildMessages(JSONValue input, ref string systemPrompt)
    {
        if (input.type != JSONType.array)
            return JSONValue([JSONValue(["role": JSONValue("user"), "content": input])]);

        JSONValue[] messages;
        bool collectingResults;
        foreach (msg; input.array)
        {
            string role;
            if (msg.type == JSONType.object && "role" in msg && msg["role"].type == JSONType.string)
                role = msg["role"].str;

            if (role == "system")
            {
                if ("content" in msg && msg["content"].type == JSONType.string)
                {
                    if (systemPrompt.length > 0)
                        systemPrompt ~= "\n";
                    systemPrompt ~= msg["content"].str;
                }
                continue;
            }
            if (role == "tool")
            {
                if ("tool_call_id" !in msg)
                    throw new FormatException("Tool result is missing its call ID.");
                JSONValue block = JSONValue([
                    "type": JSONValue("tool_result"),
                    "tool_use_id": msg["tool_call_id"],
                    "content": msg["content"]
                ]);
                if ("is_error" in msg)
                    block["is_error"] = msg["is_error"];
                if (!collectingResults)
                    messages ~= JSONValue(["role": JSONValue("user"), "content": JSONValue.emptyArray]);
                messages[$ - 1]["content"].array ~= block;
                collectingResults = true;
                continue;
            }

            collectingResults = false;
            if (role == "assistant" && "tool_calls" in msg)
                messages ~= JSONValue(["role": msg["role"], "content": assistantContent(msg)]);
            else
                messages ~= msg;
        }
        return JSONValue(messages);
    }

    private static JSONValue assistantContent(JSONValue msg)
    {
        JSONValue blocks = JSONValue.emptyArray;
        if ("content" in msg && msg["content"].type == JSONType.string && msg["content"].str.length)
            blocks.array ~= JSONValue(["type": JSONValue("text"), "text": msg["content"]]);
        else if ("content" in msg && msg["content"].type == JSONType.array)
            blocks.array = msg["content"].array.dup;

        foreach (call; msg["tool_calls"].array)
        {
            JSONValue func = call["function"];
            JSONValue input = parseJSON(func["arguments"].str);
            if (input.type != JSONType.object)
                throw new FormatException("Tool input must be an object for call '"~call["id"].str~"'.");
            blocks.array ~= JSONValue([
                "type": JSONValue("tool_use"),
                "id": call["id"],
                "name": func["name"],
                "input": input
            ]);
        }
        return blocks;
    }

    /**
     * Builds the embeddings request payload.
     *
     * Claude does not support embeddings through the Messages API.
     *
     * Throws:
     *  EndpointException because Claude has no embeddings endpoint.
     */
    override JSONValue buildEmbeddingPayload(JSONValue input)
    {
        throw new EndpointException("POST", "embeddings", 0, "not supported", "Claude does not support embeddings.");
    }

    /**
     * Parses a raw Claude Messages API JSON response into a Completion struct.
     *
     * Params:
     *  json = The raw JSON response.
     *
     * Returns:
     *  The parsed Completion.
     */
    override Completion parseCompletionResponse(JSONValue json)
    {
        Completion ret;
        ret.raw = json;
        // Throws if the JSON response contains an exception field.
        if ("error" in json)
        {
            if (json["error"].type == JSONType.string)
                throw new EndpointException("POST", "messages", 0, "error", json["error"].str);
            else if (json["error"].type == JSONType.object && "message" in json["error"])
                throw new EndpointException(
                    "POST",
                    "messages",
                    0,
                    "error",
                    json["error"]["message"].str,
                );
            else
                throw new EndpointException("POST", "messages", 0, "error", json.toPrettyString());
        }

        if ("model" in json && json["model"].type == JSONType.string)
            ret.usage.modelName = json["model"].str;
        else
            ret.usage.modelName = name;

        if ("latency" in json
            && (json["latency"].type == JSONType.float_ || json["latency"].type == JSONType.integer))
            ret.usage.latency = fromJSON!float(json["latency"]);

        // Reads an integral value from a JSON object under the primary or fallback key.
        if ("usage" in json && json["usage"].type == JSONType.object)
        {
            JSONValue usage = json["usage"];
            size_t inputTokens = "input_tokens" in usage
                ? fromJSON!size_t(usage["input_tokens"]) : 0;
            size_t cacheReadTokens = "cache_read_input_tokens" in usage
                ? fromJSON!size_t(usage["cache_read_input_tokens"]) : 0;
            size_t cacheCreationTokens = "cache_creation_input_tokens" in usage
                ? fromJSON!size_t(usage["cache_creation_input_tokens"]) : 0;
            ret.usage.promptTokens = inputTokens + cacheReadTokens + cacheCreationTokens;
            ret.usage.completionTokens = "output_tokens" in usage
                ? fromJSON!size_t(usage["output_tokens"]) : 0;
            ret.usage.totalTokens = ret.usage.promptTokens + ret.usage.completionTokens;
            ret.usage.cacheHits = cacheReadTokens;
            ret.usage.cacheMisses = inputTokens + cacheCreationTokens;
        }

        Choice choice;
        choice.raw = json;

        if ("content" in json && json["content"].type == JSONType.array)
        {
            foreach (block; json["content"].array)
            {
                if (block.type != JSONType.object)
                    continue;

                if ("type" in block && block["type"].type == JSONType.string)
                {
                    string blockType = block["type"].str;
                    if (blockType == "text" && "text" in block)
                        choice.text ~= block["text"].str;
                    else if (blockType == "thinking" && "thinking" in block)
                        choice.reasoning ~= block["thinking"].str;
                    else if (blockType == "redacted_thinking")
                        choice.reasoning ~= "[redacted thinking]";
                    else if (blockType == "tool_use")
                    {
                        ToolCall call;
                        call.id = ("id" in block) ? block["id"].str : "";
                        call.name = ("name" in block) ? block["name"].str : "";
                        if ("input" in block)
                            call.arguments = block["input"];
                        choice.toolCalls ~= call;
                    }
                }
            }
        }

        // Maps a JSON finish reason string to the FinishReason enum.
        choice.finishReason = "stop_reason" in json && json["stop_reason"].type == JSONType.string
            ? cast(FinishReason)json["stop_reason"].str : FinishReason.Unknown;

        ret.choices ~= choice;
        return ret;
    }

    /**
     * Parses a raw embeddings JSON response.
     *
     * Claude does not support embeddings.
     *
     * Throws:
     *  EndpointException because Claude has no embeddings endpoint.
     */
    override JSONValue parseEmbeddingResponse(JSONValue json)
    {
        throw new EndpointException("POST", "embeddings", 0, "not supported", "Claude does not support embeddings.");
    }
}
