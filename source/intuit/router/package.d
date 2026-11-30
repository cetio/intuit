/// Router interface and request functions operating on a maintained context.
module intuit.router;

public import intuit.router.details;
public import intuit.router.litellm;
public import intuit.router.modelsdev;
public import intuit.router.openrouter;
public import intuit.router.zen;

import intuit.context;
import intuit.json : toJSON;
import intuit.model;
import intuit.exception : FormatException;
import intuit.provider : completionPayload;
import intuit.response;
import intuit.tool : ToolRegistry;

import std.json : JSONValue, JSONType;
import std.traits : isArray;
import core.time : Duration;

/// Interface for routers that select among endpoints behind a single active model.
interface IRouter
{
    /// Gets the router name.
    ref string name();
    /// Gets the tool registry.
    ref ToolRegistry tools();
    /// Gets the maintained conversation context.
    ref Context context();

    /// Gets the active model name, or null when none is set.
    string active();
    /**
     * Sets the active model.
     *
     * Updates the context compactor token limit to the model's context window
     * and preserves existing messages.
     *
     * Params:
     *  modelName = The model name to activate.
     */
    void active(string modelName);

    /// Resolves the active model to a ModelConfig, throwing when none is set.
    ModelConfig config();
    /// Gets or creates a ModelConfig for any model by name.
    ModelConfig config(string modelName);
    /// Gets all stored model configs.
    ModelConfig[] configs();
    /// Gets the capability catalog for all known models.
    ModelDetails[string] catalog();

    /// Sends a raw completions request. Use `completions` instead.
    JSONValue _completions(JSONValue payload);
    /// Sends a streaming completions request. Use `streamCompletions` instead.
    void _streamCompletions(JSONValue payload, void delegate(string, string) onEvent);
    /// Sends a raw embeddings request. Use `embeddings` instead.
    JSONValue _embeddings(JSONValue payload);

    /// Sends a raw decisions request. Use `decisions` instead.
    JSONValue _decisions(JSONValue payload);

    /// Sets the HTTP operation timeout.
    void operationTimeout(Duration timeout);

    /// Sets the HTTP connection timeout.
    void connectTimeout(Duration timeout);

    /// Re-fetches the model catalog. Implementation defined, and may have additional behavior.
    void refresh();
}

/**
 * Send a completion request using the router's maintained context.
 *
 * Params:
 *   router = The router to send the request through.
 *   maxToolRounds = Maximum automatically handled tool rounds. Defaults to 8.
 *
 * Returns: The completion response.
 */
Completion completions(R)(R router, int maxToolRounds = 8)
    if (is(R : IRouter))
{
    return completeWithPolicy(router, maxToolRounds);
}

/**
 * Streams one completion request using the router's active model and current history.
 *
 * Params:
 *   router = The router to send the request through.
 *   onEvent = Receives the SSE event name and data. May throw to stop the request.
 */
void streamCompletions(R)(R router, void delegate(string, string) onEvent)
    if (is(R : IRouter))
{
    if (onEvent is null)
        throw new FormatException("Streaming requires an event callback.");
    if (router.active is null)
        throw new Exception("Router has no active model set.");

    JSONValue payload = completionPayload(router.config(), router.context, router.tools);
    payload["stream"] = JSONValue(true);
    router._streamCompletions(payload, onEvent);
}

private Completion completeWithPolicy(R)(R router, int maxToolRounds)
    if (is(R : IRouter))
{
    if (maxToolRounds < 0)
        throw new Exception("maxToolRounds cannot be negative.");

    Completion ret = requestCompletion(router);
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

        router.context.executePolicy(router.tools, ret.choice.toolCalls);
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
        ret = requestCompletion(router);
    }
    return ret;
}

/**
 * Send a decision request using the router's active model.
 *
 * Params:
 *   router = The router to send the request through.
 *   data = The input data.
 *   questions = The decision questions to answer.
 *
 * Returns: The decision response.
 */
Decision decisions(R, D)(R router, auto ref D data, DecisionQuestion[] questions)
    if (is(R : IRouter))
{
    if (router.active is null)
        throw new Exception("Router has no active model set.");

    ModelConfig cfg = router.config();
    JSONValue payload = cfg.buildDecisionPayload(data.toJSON(), questions);
    return cfg.parseDecisionResponse(router._decisions(payload), questions);
}

private Completion requestCompletion(R)(R router)
    if (is(R : IRouter))
{
    if (router.active is null)
        throw new Exception("Router has no active model set.");

    ModelConfig cfg = router.config();
    JSONValue payload = completionPayload(cfg, router.context, router.tools);
    JSONValue resp = router._completions(payload);
    Completion ret = cfg.parseCompletionResponse(resp);
    router.context.assistant(ret);
    return ret;
}

/**
 * Send a completion request after appending input data to the router's context.
 *
 * Params:
 *   router = The router to send the request through.
 *   data = The user input appended to the context.
 *   maxToolRounds = Maximum automatically handled tool rounds. Defaults to 8.
 *
 * Returns: The completion response.
 */
Completion completions(R, D)(R router, auto ref D data, int maxToolRounds = 8)
    if (is(R : IRouter))
{
    if (maxToolRounds < 0)
        throw new Exception("maxToolRounds cannot be negative.");
    if (router.active is null)
        throw new Exception("Router has no active model set.");
    router.context.user(data);
    return completeWithPolicy(router, maxToolRounds);
}

/**
 * Request a single embedding vector using the router's active model.
 *
 * Params:
 *   router = The router to send the request through.
 *   data = The input data to embed.
 *
 * Returns: A single embedding vector.
 */
Embedding!T embeddings(T = float, R, D)(R router, D data)
    if (is(R : IRouter) && (is(D == string) || !isArray!D))
{
    if (router.active is null)
        throw new Exception("Router has no active model set.");

    ModelConfig cfg = router.config();
    JSONValue payload = cfg.buildEmbeddingPayload(data.toJSON());
    JSONValue resp = router._embeddings(payload);
    JSONValue arr = cfg.parseEmbeddingResponse(resp);

    Embedding!T ret;
    if (arr.type == JSONType.array && arr.array.length > 0)
        ret.value = intuit.response.embedding.parseEmbeddingVector!T(arr.array[0]);
    return ret;
}

/**
 * Request embedding vectors for an array of inputs using the active model.
 *
 * Params:
 *   router = The router to send the request through.
 *   data = An array of input data to embed.
 *
 * Returns: An array of embedding vectors.
 */
Embedding!T[] embeddings(T = float, R, D)(R router, D data)
    if (is(R : IRouter) && isArray!D && !is(D == string))
{
    if (router.active is null)
        throw new Exception("Router has no active model set.");

    ModelConfig cfg = router.config();
    JSONValue payload = cfg.buildEmbeddingPayload(data.toJSON());
    JSONValue resp = router._embeddings(payload);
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
