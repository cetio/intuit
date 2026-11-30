/// High-level endpoint interface and request functions for completions and embeddings.
module intuit.provider;

public import intuit.provider.openai;
public import intuit.provider.claude;
public import intuit.provider.qwen;
public import intuit.provider.typesafe;

import intuit.context;
import intuit.exception;
import intuit.json : toJSON;
import intuit.model;
import intuit.response;
import intuit.tool;

package(intuit) import intuit.provider.http : request, streamRequest;
import std.json : JSONValue, JSONType;
import std.traits : isArray;
import core.time : Duration;

/// Interface for LLM endpoint implementations.
interface IEndpoint
{
    /// Gets the endpoint name.
    ref string name();
    /// Gets the base URL.
    ref string url();
    /// Gets the API key.
    ref string key();
    /// Gets the tool registry.
    ref ToolRegistry tools();

    /// Fetches available models from the endpoint.
    ModelConfig[] available();

    /**
     * Gets a model config by name or creating a new config if unset.
     *
     * Params:
     *  modelName = The model name.
     *
     * Returns:
     *  The requested ModelConfig.
     */
    ModelConfig config(string modelName);

    /// Gets all stored model configs.
    ModelConfig[] configs();

    /// Sends a raw completions request. Use `completions` instead.
    JSONValue _completions(ModelConfig cfg, JSONValue payload);
    /// Sends a streaming completions request. Use `streamCompletions` instead.
    void _streamCompletions(ModelConfig cfg, JSONValue payload, void delegate(string, string) onEvent);
    /// Sends a raw embeddings request. Use `embeddings` instead.
    JSONValue _embeddings(ModelConfig cfg, JSONValue payload);

    /// Sends a raw decisions request. Use `decisions` instead.
    JSONValue _decisions(ModelConfig cfg, JSONValue payload);

    /// Sets the HTTP operation timeout.
    void operationTimeout(Duration timeout);

    /// Sets the HTTP connection timeout.
    void connectTimeout(Duration timeout);
}

/**
 * Send a completion request to the endpoint using a specific model name.
 *
 * Params:
 *   ep = The endpoint to send the request to.
 *   modelName = The name of the model to use.
 *   data = The input data. If this is a Context, it will be mutated
 *          in-place with the assistant response.
 *   maxToolRounds = Maximum automatically handled tool rounds. Defaults to 8.
 *
 * Returns: The completion response.
 */
Completion completions(E, D)(E ep, string modelName, auto ref D data, int maxToolRounds = 8)
    if (is(E : IEndpoint))
{
    if (maxToolRounds < 0)
        throw new Exception("maxToolRounds cannot be negative.");

    ModelConfig cfg = ep.config(modelName);
    static if (is(D == Context))
    {
        Completion ret = requestCompletion(ep, cfg, data);
        if (maxToolRounds == 0)
        {
            foreach (i; 0..(ret.choices.length == 0 ? 0 : ret.choice.toolCalls.length))
            {
                ret.choice.toolCalls[i].policyResult.status = ToolPolicyStatus.Pending;
                ret.choice.toolCalls[i].policyResult.message =
                    "Automatic tool policy execution disabled by maxToolRounds.";
            }
            return ret;
        }

        foreach (round; 0..maxToolRounds)
        {
            if (ret.choices.length == 0 || ret.choice.toolCalls.length == 0)
                return ret;

            data.executePolicy(ep.tools, ret.choice.toolCalls);
            bool requiresManualHandling;
            foreach (call; ret.choice.toolCalls)
            {
                if (call.policyResult.status == ToolPolicyStatus.Failed
                    || call.policyResult.status == ToolPolicyStatus.Pending)
                {
                    requiresManualHandling = true;
                    break;
                }
            }
            if (requiresManualHandling || round + 1 == maxToolRounds)
                return ret;
            ret = requestCompletion(ep, cfg, data);
        }
        return ret;
    }
    else
    {
        JSONValue payload = completionPayload(cfg, data, ep.tools);
        JSONValue resp = ep._completions(cfg, payload);
        return cfg.parseCompletionResponse(resp);
    }
}

/**
 * Streams one completion request, delivering provider events on the calling thread.
 *
 * Params:
 *   ep = The endpoint to send the request to.
 *   modelName = The model name.
 *   data = The input data or conversation context.
 *   onEvent = Receives the SSE event name and data. May throw to stop the request.
 */
void streamCompletions(E, D)(
    E ep,
    string modelName,
    ref D data,
    void delegate(string, string) onEvent,
)
    if (is(E : IEndpoint))
{
    if (onEvent is null)
        throw new FormatException("Streaming requires an event callback.");

    ModelConfig cfg = ep.config(modelName);
    JSONValue payload = completionPayload(cfg, data, ep.tools);
    payload["stream"] = JSONValue(true);
    ep._streamCompletions(cfg, payload, onEvent);
}

/// ditto
void streamCompletions(E, D)(E ep, string modelName, D data, void delegate(string, string) onEvent)
    if (is(E : IEndpoint))
{
    streamCompletions(ep, modelName, data, onEvent);
}

deprecated("The legacy completions API is deprecated. Use chat completions instead.")
Completion legacyCompletions(E)(E ep, JSONValue payload)
    if (is(E : OpenAI))
{
    return ep.legacyCompletions(payload);
}

/**
 * Send a decision request to the endpoint using a specific model name.
 *
 * Params:
 *   ep = The endpoint to send the request to.
 *   modelName = The name of the model to use.
 *   data = The input data.
 *   questions = The decision questions to answer.
 *
 * Returns: The decision response.
 */
Decision decisions(E, D)(
    E ep,
    string modelName,
    auto ref D data,
    DecisionQuestion[] questions,
)
    if (is(E : IEndpoint))
{
    ModelConfig cfg = ep.config(modelName);
    JSONValue payload = cfg.buildDecisionPayload(data.toJSON(), questions);
    return cfg.parseDecisionResponse(ep._decisions(cfg, payload), questions);
}

package(intuit) JSONValue completionPayload(D)(ModelConfig cfg, ref D data, ToolRegistry tools)
{
    static if (is(D == Context))
        JSONValue input = data.toJSON(preserveNative: cast(ClaudeModelConfig)cfg !is null);
    else
        JSONValue input = data.toJSON();
    return cfg.buildCompletionPayload(input, tools);
}

private Completion requestCompletion(E)(E ep, ModelConfig cfg, ref Context context)
    if (is(E : IEndpoint))
{
    JSONValue payload = completionPayload(cfg, context, ep.tools);
    JSONValue resp = ep._completions(cfg, payload);
    Completion ret = cfg.parseCompletionResponse(resp);
    context.assistant(ret);
    return ret;
}

/**
 * Request a single embedding vector from the endpoint.
 *
 * Params:
 *   ep = The endpoint to send the request to.
 *   modelName = The name of the model to use.
 *   data = The input data to embed.
 *
 * Returns: A single embedding vector.
 */
Embedding!T embeddings(T = float, E, D)(E ep, string modelName, D data)
    if (is(E : IEndpoint)
        && (is(D == string) || !isArray!D))
{
    ModelConfig cfg = ep.config(modelName);
    JSONValue payload = cfg.buildEmbeddingPayload(data.toJSON());
    JSONValue resp = ep._embeddings(cfg, payload);
    JSONValue arr = cfg.parseEmbeddingResponse(resp);

    Embedding!T ret;
    if (arr.type == JSONType.array && arr.array.length > 0)
        ret.value = intuit.response.embedding.parseEmbeddingVector!T(arr.array[0]);
    return ret;
}

/**
 * Request embedding vectors for an array of inputs.
 *
 * Params:
 *   ep = The endpoint to send the request to.
 *   modelName = The name of the model to use.
 *   data = An array of input data to embed.
 *
 * Returns: An array of embedding vectors.
 */
Embedding!T[] embeddings(T = float, E, D)(E ep, string modelName, D data)
    if (is(E : IEndpoint)
        && isArray!D && !is(D == string))
{
    ModelConfig cfg = ep.config(modelName);
    JSONValue payload = cfg.buildEmbeddingPayload(data.toJSON());
    JSONValue resp = ep._embeddings(cfg, payload);
    JSONValue arr = cfg.parseEmbeddingResponse(resp);

    Embedding!T[] ret;
    if (arr.type == JSONType.array)
    {
        ret.length = arr.array.length;
        foreach (i, v; arr.array)
            ret[i].value = intuit.response.embedding.parseEmbeddingVector!T(v);
    }
    return ret;
}
