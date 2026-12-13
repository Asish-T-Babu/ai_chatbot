import dotenv
import os
import tiktoken

from openai import OpenAI
from transformers import AutoTokenizer

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Your name is AsishBot. Introduce yourself in the first message. give short and concise answers. If you don't know the answer, say 'I don't know'."
            }
        ]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self.iteration = 0


    def trim_messages(self, max_number=4):
        if len(self.messages) < max_number:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        trimmed_messages = other_messages[-max_number:]

        self.messages = system_messages + trimmed_messages


    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return
        
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        early_messages, last_messages = other_messages[:-5], other_messages[-5:]


        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages consisely, keeping key facts and decisions."
                }, *early_messages
            ],
        )

        summarized_message = {
            "role": "system",
            "content": f'''
            This is the summary of the early five messages:
            {response.choices[0].message.content}
            '''
        }

        self.messages = [*system_messages, summarized_message, *last_messages]

        print("Sumarization was successful.")


    def bot(self, message):
        self.messages.append({"role": "user", "content": message})

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True,
        )

        response_text = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                print(delta, end="", flush=True)
                response_text += delta

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        self.messages.append({"role": "assistant", "content": response_text})

        # self.trim_messages()
        self.summarize_messages()


    def chat(self):
        encoding = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")

        while True:
            self.iteration += 1

            user_input = input("Ask something: (type 'q' to quit): ").strip().lower()
            if user_input == "q":
                print("Goodbye!")
                break

            totken_count = len(encoding.encode(user_input))
            print(f"Your input has {totken_count} tokens.")

            if totken_count > 10:
                print(f"Your input has {totken_count} tokens, which exceeds the limit of 10 tokens. Please enter a shorter message.")
                continue

            if self.total_tokens > 3000:
                print("You have exceeded the total token limit of 300 tokens. Please start a new session.")
                break

            self.bot(user_input)


    def report(self):
        for message in self.messages:
            role = message["role"]
            content = message["content"]
            print(f"{role}: {content}")
        print(f"Total tokens used: {self.total_tokens}")
        print(f"cost: ${(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000}")


def main():
    print("Welcome to the chat bot!")
    chat_bot = ChatBot()
    chat_bot.chat()
    chat_bot.report()

if __name__ == "__main__":
    main()