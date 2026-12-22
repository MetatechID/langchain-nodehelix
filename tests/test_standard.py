"""LangChain's own checks for chat model packages. They need no key."""

from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_nodehelix import ChatNodeHelix


class TestStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self):
        return ChatNodeHelix

    @property
    def chat_model_params(self):
        return {"model": "deepseek-v4.1-flash", "api_key": "nh_sk_test"}

    @property
    def init_from_env_params(self):
        return (
            {"NODEHELIX_API_KEY": "nh_sk_env", "NODEHELIX_BASE_URL": "https://x.test/v1"},
            {"model": "deepseek-v4.1-flash"},
            {"api_key": "nh_sk_env", "api_base": "https://x.test/v1"},
        )
