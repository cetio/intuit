/// LiteLLM proxy router with dynamic model discovery over the `/v1/model/info` endpoint.
module intuit.router.litellm;

import intuit.context;
import intuit.json : fromJSON;
import intuit.model;
import intuit.provider : request;
import intuit.router.details;
import intuit.response;
import intuit.router;
import intuit.tool;

import std.json : JSONType, JSONValue;
import std.net.curl : HTTP;
import core.time : Duration;

/**
 * LiteLLM router implementation.
 *
 * For now this only exposes the proxy's model catalog via the
 * `/v1/model/info` endpoint.  Completions, embeddings, etc.
 * are not yet wired through.
 */
class LiteLLM : IRouter
{
private:
    string _name;
    string _url;
    string _key;
    ToolRegistry _tools;
    Context _context;
    string _active;
    ModelConfig[string] _configs;
    HTTP _http;
    ModelDetails[string] _catalog;

public:
    /**
     * Constructs a LiteLLM router.
     *
     * The provided URL is used as-is and the caller is responsible for
     * supplying the correct base URL for the endpoint.
     *
     * Params:
     *  url = The base URL of the LiteLLM proxy, defaulting to localhost.
     *  key = Optional API key for the proxy.
     *  name = Display name for the router.
     */
    this(string url = "http://localhost:4000", string key = null, string name = "LiteLLM")
    {
        this._name = name;
        this._url = url;
        this._key = key;
        this._http = HTTP();
        this._context.compactor = new Compactor();
    }

    override void operationTimeout(Duration timeout)
    {
        _http.operationTimeout = timeout;
    }

    override void connectTimeout(Duration timeout)
    {
        _http.connectTimeout = timeout;
    }

    override ref string name()
        => _name;

    override ref ToolRegistry tools()
        => _tools;

    override ref Context context()
        => _context;

    override string active()
        => _active;

    override void active(string modelName)
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    override ModelConfig config()
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    override ModelConfig config(string modelName)
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    override ModelConfig[] configs()
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    override ModelDetails[string] catalog()
    {
        if (_catalog.length == 0)
            refresh();
        return _catalog;
    }

    override JSONValue _completions(JSONValue payload)
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    override void _streamCompletions(JSONValue payload, void delegate(string, string) onEvent)
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    override JSONValue _decisions(JSONValue payload)
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    override JSONValue _embeddings(JSONValue payload)
    {
        throw new Exception("LiteLLM router currently only supports catalog access.");
    }

    /// Re-fetches the model catalog.
    override void refresh()
    {
        JSONValue json = _http.request(HTTP.Method.get, _url~"/v1/model/info", buildHeaders());
        _catalog = null;
        if ("data" in json && json["data"].type == JSONType.array)
        {
            foreach (item; json["data"].array)
            {
                ModelDetails details = parseDetails(item);
                if (details.id.length > 0)
                    _catalog[details.id] = details;
            }
        }
    }

private:
    string[string] buildHeaders()
    {
        string[string] ret;
        ret["Content-Type"] = "application/json";
        if (_key.length > 0)
            ret["Authorization"] = "Bearer "~_key;
        return ret;
    }

    /// Parses a single `/v1/model/info` entry into ModelDetails.
    static ModelDetails parseDetails(JSONValue item)
    {
        ModelDetails ret;
        if (item.type != JSONType.object)
            return ret;

        ret.id = "model_name" in item ? item["model_name"].str : null;

        JSONValue modelInfo;
        if ("model_info" in item && item["model_info"].type == JSONType.object)
            modelInfo = item["model_info"];

        if ("key" in modelInfo && modelInfo["key"].type == JSONType.string)
            ret.name = modelInfo["key"].str;
        if (ret.name.length == 0)
            ret.name = ret.id;

        if ("max_input_tokens" in modelInfo && modelInfo["max_input_tokens"].type == JSONType.integer)
            ret.contextLength = cast(size_t)modelInfo["max_input_tokens"].integer;
        if (ret.contextLength == 0 && "max_tokens" in modelInfo
            && modelInfo["max_tokens"].type == JSONType.integer)
            ret.contextLength = cast(size_t)modelInfo["max_tokens"].integer;

        if ("max_output_tokens" in modelInfo && modelInfo["max_output_tokens"].type == JSONType.integer)
            ret.maxCompletionTokens = cast(size_t)modelInfo["max_output_tokens"].integer;
        if (ret.maxCompletionTokens == 0 && "max_tokens" in modelInfo
            && modelInfo["max_tokens"].type == JSONType.integer)
            ret.maxCompletionTokens = cast(size_t)modelInfo["max_tokens"].integer;

        if ("input_cost_per_token" in modelInfo && modelInfo["input_cost_per_token"].type != JSONType.null_)
            ret.promptCost = modelInfo["input_cost_per_token"].fromJSON!double * 1_000_000;
        if ("output_cost_per_token" in modelInfo && modelInfo["output_cost_per_token"].type != JSONType.null_)
            ret.completionCost = modelInfo["output_cost_per_token"].fromJSON!double * 1_000_000;

        ret.inputModalities = [Modality.Text];

        if ("mode" in modelInfo && modelInfo["mode"].type == JSONType.string)
        {
            switch (modelInfo["mode"].str)
            {
            case "chat", "completion", "text":
                ret.outputModalities ~= Modality.Text;
                break;
            case "embedding":
                ret.outputModalities ~= Modality.Embedding;
                break;
            case "image_generation", "image":
                ret.outputModalities ~= Modality.Image;
                break;
            case "audio_speech", "audio":
                ret.outputModalities ~= Modality.Audio;
                break;
            case "audio_transcription", "transcription":
                ret.outputModalities ~= Modality.Transcription;
                break;
            case "rerank":
                ret.outputModalities ~= Modality.Rerank;
                break;
            case "pdf":
                ret.outputModalities ~= Modality.PDF;
                break;
            default:
                break;
            }
        }

        if ("supports_vision" in modelInfo && modelInfo["supports_vision"].type == JSONType.true_)
            ret.inputModalities ~= Modality.Image;
        if ("supports_audio_input" in modelInfo && modelInfo["supports_audio_input"].type == JSONType.true_)
            ret.inputModalities ~= Modality.Audio;
        if ("supports_pdf_input" in modelInfo && modelInfo["supports_pdf_input"].type == JSONType.true_)
            ret.inputModalities ~= Modality.PDF;

        if ("supports_audio_output" in modelInfo && modelInfo["supports_audio_output"].type == JSONType.true_)
            ret.outputModalities ~= Modality.Audio;

        if ("supports_function_calling" in modelInfo
            && modelInfo["supports_function_calling"].type == JSONType.true_)
            ret.capabilities ~= ModelCapability.Tools;
        if ("supports_tool_choice" in modelInfo && modelInfo["supports_tool_choice"].type == JSONType.true_)
            ret.capabilities ~= ModelCapability.ToolChoice;
        if ("supports_response_schema" in modelInfo && modelInfo["supports_response_schema"].type == JSONType.true_)
            ret.capabilities ~= ModelCapability.ResponseFormat;
        if ("supports_system_messages" in modelInfo && modelInfo["supports_system_messages"].type == JSONType.true_)
            ret.capabilities ~= ModelCapability.System;
        if ("supports_reasoning" in modelInfo && modelInfo["supports_reasoning"].type == JSONType.true_)
            ret.capabilities ~= ModelCapability.Reasoning;
        if ("supports_prompt_caching" in modelInfo && modelInfo["supports_prompt_caching"].type == JSONType.true_)
            ret.capabilities ~= ModelCapability.PromptCaching;
        if ("supports_web_search" in modelInfo && modelInfo["supports_web_search"].type == JSONType.true_)
            ret.capabilities ~= ModelCapability.WebSearch;

        return ret;
    }
}
