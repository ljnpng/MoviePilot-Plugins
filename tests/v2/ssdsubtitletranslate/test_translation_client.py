from app.plugins.ssdsubtitletranslate.translate.openai_translate import OpenAi


def test_configured_proxy_initializes_with_installed_httpx():
    translator = OpenAi(
        api_key="test",
        api_url="https://example.invalid/",
        model="test-model",
        proxy={"https": "http://127.0.0.1:1"},
    )
    try:
        assert str(translator.client.base_url) == "https://example.invalid/v1/"
    finally:
        translator.close()


def test_retry_budget_is_not_multiplied_by_sdk_retries(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import httpx
    import openai

    translator = OpenAi(api_key="test")
    assert translator.client.max_retries == 0
    translator.close()
    response = httpx.Response(503, request=httpx.Request("POST", "https://example.invalid"))
    error = openai.APIStatusError("temporarily unavailable", response=response, body=None)
    create = Mock(side_effect=[error, error, SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="你好"))])])
    translator.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("app.plugins.ssdsubtitletranslate.translate.openai_translate.time.sleep", lambda _: None)
    success, translated = translator.translate_to_zh("Hello", max_retries=2)
    assert success and translated == "你好"
    assert create.call_count == 3


def test_authentication_error_is_not_retried_or_exposed():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import httpx
    import openai

    response = httpx.Response(401, request=httpx.Request("POST", "https://example.invalid"))
    error = openai.AuthenticationError("Invalid key: secret-test-key", response=response, body=None)
    create = Mock(side_effect=error)
    translator = object.__new__(OpenAi)
    translator._model = "test-model"
    translator.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    success, message = translator.translate_to_zh("Hello", max_retries=3)
    assert not success and "401" in message
    assert "secret-test-key" not in message
    create.assert_called_once()


def test_empty_model_response_fails_without_retries():
    from types import SimpleNamespace
    from unittest.mock import Mock

    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  "))]))
    translator = object.__new__(OpenAi)
    translator._model = "test-model"
    translator.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    success, message = translator.translate_to_zh("Hello", max_retries=3)
    assert not success and "空译文" in message
    create.assert_called_once()
