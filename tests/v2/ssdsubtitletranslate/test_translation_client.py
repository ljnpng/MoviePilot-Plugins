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
