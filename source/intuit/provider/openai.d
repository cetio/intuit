/// OpenAI-compatible endpoint implementation.
module intuit.provider.openai;

public import intuit.provider;
import intuit.model;
import intuit.response : Completion;
import intuit.tool;

import std.net.curl : HTTP;
import std.json : JSONType, JSONValue;
import core.time : Duration;

/// OpenAI-compatible LLM endpoint.
class OpenAI : IEndpoint
{
private:
    string _name;
    string _key;
    ToolRegistry _tools;

protected:
    string _url;
    HTTP _http;
    ModelConfig[] _configs;

    string[string] buildHeaders()
    {
        string[string] ret = ["Content-Type": "application/json"];
        if (_key.length > 0)
            ret["Authorization"] = "Bearer "~_key;
        return ret;
    }

public:
    /**
     * Constructs an OpenAI endpoint.
     *
     * The provided URL is used as-is and the caller is responsible for
     * supplying the correct base URL for the endpoint.
     *
     * Params:
     *  url = The base URL of the endpoint.
     *  key = Optional API key.
     *  name = Display name for the endpoint.
     */
    this(string url, string key = null, string name = "OpenAI")
    {
        _name = name;
        _url = url;
        _key = key;
        _http = HTTP();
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

    override ref string url()
        => _url;

    override ref string key()
        => _key;

    override ref ToolRegistry tools()
        => _tools;

    override ModelConfig[] available()
    {
        JSONValue json = _http.request(HTTP.Method.get, _url~"/v1/models", buildHeaders());
        if ("data" in json && json["data"].type == JSONType.array)
        {
            foreach (item; json["data"].array)
            {
                string name = "id" in item ? item["id"].str : null;
                if (name is null)
                    continue;

                bool found = false;
                foreach (cfg; _configs)
                {
                    if (cfg.name == name)
                    {
                        found = true;
                        break;
                    }
                }
                if (!found)
                    _configs ~= new ModelConfig(name);
            }
        }
        return _configs;
    }

    override ModelConfig config(string modelName)
    {
        foreach (cfg; _configs)
        {
            if (cfg.name == modelName)
                return cfg;
        }
        
        _configs ~= new ModelConfig(modelName);
        return _configs[$ - 1];
    }

    override ModelConfig[] configs()
        => _configs;

    override JSONValue _completions(ModelConfig cfg, JSONValue payload)
    {
        return _http.request(
            HTTP.Method.post,
            _url~"/v1/chat/completions",
            buildHeaders(),
            payload,
        );
    }

    override void _streamCompletions(ModelConfig cfg, JSONValue payload, void delegate(string, string) onEvent)
    {
        _http.streamRequest(_url~"/v1/chat/completions", buildHeaders(), payload, onEvent);
    }

    deprecated("The legacy completions API is deprecated. Use chat completions instead.")
    Completion legacyCompletions(JSONValue payload)
    {
        return new ModelConfig("model" in payload ? payload["model"].str : null).parseCompletionResponse(_http.request(
            HTTP.Method.post,
            _url~"/v1/completions",
            buildHeaders(),
            payload,
        ));
    }

    override JSONValue _decisions(ModelConfig cfg, JSONValue payload)
    {
        return _http.request(
            HTTP.Method.post,
            _url~"/v1/decisions",
            buildHeaders(),
            payload,
        );
    }

    override JSONValue _embeddings(ModelConfig cfg, JSONValue payload)
    {
        return _http.request(
            HTTP.Method.post,
            _url~"/v1/embeddings",
            buildHeaders(),
            payload,
        );
    }
}
