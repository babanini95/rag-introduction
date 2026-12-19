from rag_helper import RAGBase


class GeminiRAG(RAGBase):
    def __init__(self, *args, model="gemini-3.1-flash-lite", **kwargs):
        super().__init__(*args, model=model, **kwargs)

    def llm(self, prompt):
        response = self.llm_client.interactions.create(
            model=self.model, input=prompt, system_instructions=self.instructions
        )
        return response.output_text
