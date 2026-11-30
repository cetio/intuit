module tests.provider.claude.model;

import intuit.model : ModelConfig;
import intuit.provider.claude.model;
import intuit.response;
import intuit.tool : Tool;
import unit_threaded;
import std.json : JSONValue, JSONType;

@Name("completionsJSON builds correct payload")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");
    cfg.maxTokens = 1024;
    cfg.temperature = 0.5;
    cfg.system = "Be helpful.";

    JSONValue input = JSONValue.emptyArray;
    JSONValue msg = JSONValue.emptyObject;
    msg["role"] = JSONValue("user");
    msg["content"] = JSONValue("Hello");
    input.array ~= msg;

    JSONValue payload = cfg.buildCompletionPayload(input);

    payload["model"].str.should == "claude-opus-4-8";
    payload["max_tokens"].integer.should == 1024;
    payload["temperature"].floating.should == 0.5;
    payload["system"].str.should == "Be helpful.";
    payload["messages"].type.should == JSONType.array;
    payload["messages"].array.length.should == 1;
}

@Name("buildCompletionPayload uses the Anthropic structured output format")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");
    JSONValue schema = JSONValue.emptyObject;
    schema["type"] = JSONValue("object");
    schema["properties"] = JSONValue.emptyObject;
    schema["properties"]["answer"] = JSONValue("string");
    schema["required"] = JSONValue([JSONValue("answer")]);
    schema["additionalProperties"] = JSONValue(false);
    cfg.setResponseSchema("screen_result", schema);

    JSONValue payload = cfg.buildCompletionPayload(JSONValue("Classify this content."));
    JSONValue format = payload["output_config"]["format"];

    format["type"].str.should == "json_schema";
    format["schema"]["properties"]["answer"]["type"].str.should == "string";
    format["schema"]["additionalProperties"].boolean.should == false;
    format.object.length.should == 2;
    assert("response_format" !in payload);
}

@Name("buildCompletionPayload translates tool liability to Anthropic choices")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");

    foreach (string liability; ["auto", "required", "none"])
    {
        cfg.setToolLiability(liability);
        JSONValue payload = cfg.buildCompletionPayload(JSONValue("Hello"));
        payload["tool_choice"]["type"].str.should ==
            (liability == "required" ? "any" : liability);
    }
}

@Name("buildCompletionPayload translates a required tool to Anthropic format")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");
    Tool tool = new Tool(
        "get_weather",
        "Get the weather.",
        JSONValue.emptyObject,
        (JSONValue args) => args
    );
    cfg.setRequiredTool(tool);

    JSONValue payload = cfg.buildCompletionPayload(JSONValue("Hello"));

    payload["tool_choice"]["type"].str.should == "tool";
    payload["tool_choice"]["name"].str.should == "get_weather";
}

@Name("buildCompletionPayload extracts role system messages to top level")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");
    cfg.system = "Original system.";

    JSONValue input = JSONValue.emptyArray;
    
    JSONValue sysMsg = JSONValue.emptyObject;
    sysMsg["role"] = JSONValue("system");
    sysMsg["content"] = JSONValue("Extracted system.");
    input.array ~= sysMsg;

    JSONValue userMsg = JSONValue.emptyObject;
    userMsg["role"] = JSONValue("user");
    userMsg["content"] = JSONValue("Hello");
    input.array ~= userMsg;

    JSONValue payload = cfg.buildCompletionPayload(input);

    payload["system"].str.should == "Original system.\nExtracted system.";
    payload["messages"].array.length.should == 1;
    payload["messages"].array[0]["role"].str.should == "user";
}

@Name("buildCompletionPayload wraps raw string input")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");
    JSONValue payload = cfg.buildCompletionPayload(JSONValue("Hello"));

    payload["messages"].type.should == JSONType.array;
    payload["messages"].array.length.should == 1;
    payload["messages"].array[0]["role"].str.should == "user";
    payload["messages"].array[0]["content"].str.should == "Hello";
}

@Name("parseCompletionResponse extracts text and finish reason")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");

    JSONValue json = JSONValue.emptyObject;
    json["id"] = JSONValue("msg_01");
    json["type"] = JSONValue("message");
    json["role"] = JSONValue("assistant");

    JSONValue content = JSONValue.emptyArray;
    JSONValue block = JSONValue.emptyObject;
    block["type"] = JSONValue("text");
    block["text"] = JSONValue("Hello!");
    content.array ~= block;
    json["content"] = content;

    json["model"] = JSONValue("claude-opus-4-8");
    json["stop_reason"] = JSONValue("end_turn");
    json["stop_sequence"] = JSONValue(null);
    json["usage"] = JSONValue.emptyObject;
    json["usage"]["input_tokens"] = JSONValue(12);
    json["usage"]["output_tokens"] = JSONValue(6);

    Completion completion = cfg.parseCompletionResponse(json);

    completion.choices.length.should == 1;
    completion.choices[0].text.should == "Hello!";
    completion.choices[0].finishReason.should == FinishReason.EndTurn;
    completion.usage.promptTokens.should == 12;
    completion.usage.completionTokens.should == 6;
    completion.usage.totalTokens.should == 18;
}

@Name("parseCompletionResponse extracts tool use blocks")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");

    JSONValue json = JSONValue.emptyObject;
    json["id"] = JSONValue("msg_02");
    json["type"] = JSONValue("message");
    json["role"] = JSONValue("assistant");

    JSONValue content = JSONValue.emptyArray;
    JSONValue block = JSONValue.emptyObject;
    block["type"] = JSONValue("tool_use");
    block["id"] = JSONValue("toolu_01");
    block["name"] = JSONValue("get_weather");
    block["input"] = JSONValue.emptyObject;
    block["input"]["location"] = JSONValue("San Francisco");
    content.array ~= block;
    json["content"] = content;

    json["model"] = JSONValue("claude-opus-4-8");
    json["stop_reason"] = JSONValue("tool_use");

    Completion completion = cfg.parseCompletionResponse(json);

    completion.choices.length.should == 1;
    completion.choices[0].toolCalls.length.should == 1;
    completion.choices[0].toolCalls[0].id.should == "toolu_01";
    completion.choices[0].toolCalls[0].name.should == "get_weather";
    completion.choices[0].finishReason.should == FinishReason.ToolUse;
}

@Name("parseCompletionResponse captures usage metadata and latency")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");

    JSONValue json = JSONValue.emptyObject;
    json["id"] = JSONValue("msg_03");
    json["type"] = JSONValue("message");
    json["role"] = JSONValue("assistant");
    json["model"] = JSONValue("claude-opus-4-8-resolved");
    json["latency"] = JSONValue(123.456f);

    JSONValue content = JSONValue.emptyArray;
    JSONValue block = JSONValue.emptyObject;
    block["type"] = JSONValue("text");
    block["text"] = JSONValue("Hello!");
    content.array ~= block;
    json["content"] = content;

    json["stop_reason"] = JSONValue("end_turn");
    json["usage"] = JSONValue.emptyObject;
    json["usage"]["input_tokens"] = JSONValue(10);
    json["usage"]["output_tokens"] = JSONValue(5);
    json["usage"]["cache_read_input_tokens"] = JSONValue(3);
    json["usage"]["cache_creation_input_tokens"] = JSONValue(2);

    Completion completion = cfg.parseCompletionResponse(json);

    completion.usage.modelName.should == "claude-opus-4-8-resolved";
    completion.usage.latency.should == 123.456f;
    completion.usage.promptTokens.should == 15;
    completion.usage.completionTokens.should == 5;
    completion.usage.totalTokens.should == 20;
    completion.usage.cacheHits.should == 3;
    completion.usage.cacheMisses.should == 12;
}

@Name("parseCompletionResponse falls back to config name when model is missing")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");

    JSONValue json = JSONValue.emptyObject;
    json["id"] = JSONValue("msg_04");
    json["type"] = JSONValue("message");
    json["role"] = JSONValue("assistant");
    json["content"] = JSONValue.emptyArray;
    json["stop_reason"] = JSONValue("end_turn");
    json["usage"] = JSONValue.emptyObject;
    json["usage"]["input_tokens"] = JSONValue(1);
    json["usage"]["output_tokens"] = JSONValue(1);

    Completion completion = cfg.parseCompletionResponse(json);

    completion.usage.modelName.should == "claude-opus-4-8";
    completion.usage.promptTokens.should == 1;
    completion.usage.completionTokens.should == 1;
    completion.usage.totalTokens.should == 2;
}

@Name("embeddingsJSON throws for Claude")
unittest
{
    ClaudeModelConfig cfg = new ClaudeModelConfig("claude-opus-4-8");
    cfg.parseEmbeddingResponse(JSONValue("test")).shouldThrow!Exception;
}

@Name("Claude translates assistant calls and groups parallel results")
unittest
{
    import intuit.context : Context;
    import std.json : parseJSON;

    ModelConfig cfg = new ClaudeModelConfig("claude");
    Context ctx;
    ToolCall[] calls = [
        ToolCall("a", "lookup", parseJSON(`{"key":"one"}`)),
        ToolCall("b", "lookup", parseJSON(`{"key":"two"}`))
    ];
    ctx.assistant("Checking.", calls).tool("b", "failed", true).tool("a", `{"ok":true}`);
    string before = ctx.toJSON().toString();
    JSONValue messages = cfg.buildCompletionPayload(ctx.toJSON(preserveNative: true))["messages"];
    messages.should == parseJSON(`[
        {"role":"assistant","content":[
            {"type":"text","text":"Checking."},
            {"type":"tool_use","id":"a","name":"lookup","input":{"key":"one"}},
            {"type":"tool_use","id":"b","name":"lookup","input":{"key":"two"}}
        ]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"b","content":"failed","is_error":true},
            {"type":"tool_result","tool_use_id":"a","content":"{\"ok\":true}"}
        ]}
    ]`);
    ctx.toJSON().toString().should == before;
    cfg.buildCompletionPayload(messages)["messages"].should == messages;

    ctx.clear().assistant("", calls[0..1]).tool("a", 1);
    JSONValue raw = cfg.buildCompletionPayload(ctx.toJSON());
    raw["messages"][0]["content"].array.length.should == 1;
    raw["messages"][0]["content"][0]["type"].str.should == "tool_use";
}

@Name("Claude requires a call ID to translate a tool result")
unittest
{
    import intuit.context : Context;
    import intuit.exception : FormatException;

    ClaudeModelConfig cfg = new ClaudeModelConfig("claude");
    Context ctx;
    ctx.tool("unlinked result");
    cfg.buildCompletionPayload(ctx.toJSON(preserveNative: true)).shouldThrow!FormatException;
}

@Name("Claude replays signed assistant content when continuing a tool call")
unittest
{
    import intuit.context : Context;
    import std.json : parseJSON;

    ModelConfig cfg = new ClaudeModelConfig("claude");
    JSONValue response = parseJSON(`{"content":[
        {"type":"thinking","thinking":"Check inputs.","signature":"signed"},
        {"type":"tool_use","id":"a","name":"lookup","input":{}},
        {"type":"text","text":"One more."},
        {"type":"tool_use","id":"b","name":"lookup","input":{}}
    ],"stop_reason":"tool_use"}`);
    Context ctx;
    ctx.user("Look up both items.").assistant(cfg.parseCompletionResponse(response));
    ctx.tool("a", 1).tool("b", 2);
    JSONValue messages = cfg.buildCompletionPayload(ctx.toJSON(preserveNative: true))["messages"];
    messages[1]["content"].should == response["content"];
    messages[2]["content"].should == parseJSON(`[
        {"type":"tool_result","tool_use_id":"a","content":"1"},
        {"type":"tool_result","tool_use_id":"b","content":"2"}
    ]`);
}
