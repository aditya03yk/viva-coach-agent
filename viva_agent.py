"""
Viva Coach Agent
CIA-3 | BTAM531 - Artificial Intelligence

An adaptive examiner agent that interviews the student like a real viva.
  PERCEIVE : student's answers (+ optional study material / project code)
  DECIDE   : picks the weakest topic and adjusts question difficulty
  ACT      : asks the question, scores the answer, gives feedback, writes a report

LLM mode (GEMINI_API_KEY set): questions are generated from YOUR material.
Offline mode: uses a built-in AI-course question bank with keyword scoring.

Usage:
    python viva_agent.py                 # offline bank (or Gemini on general AI topics)
    python viva_agent.py mycode.py       # Gemini examines you on your own file
"""
import json
import os
import sys

NUM_QUESTIONS = 8

# ------------------------------------------------------------ offline bank --
# topic -> list of (level, question, keywords)
BANK = {
    "Intelligent Agents": [
        (1, "What is an intelligent agent?", ["environment", "percep", "act", "goal"]),
        (3, "Difference between goal-based and utility-based agents?", ["goal", "utility", "better", "measure"]),
        (5, "What is PEAS? Give PEAS for a self-driving car.", ["performance", "environment", "actuator", "sensor"]),
    ],
    "Search": [
        (1, "What is BFS and where is it used?", ["level", "queue", "shortest", "breadth"]),
        (3, "Compare BFS and DFS on memory and completeness.", ["memory", "stack", "queue", "complete", "depth"]),
        (5, "Why is A* optimal? What is an admissible heuristic?", ["admissible", "overestimate", "g(n)", "h(n)", "f(n)"]),
    ],
    "Machine Learning": [
        (1, "What is supervised learning?", ["label", "train", "predict", "data"]),
        (3, "What is overfitting and how do you reduce it?", ["training", "generaliz", "regulariz", "validation", "more data"]),
        (5, "Explain the bias-variance tradeoff.", ["bias", "variance", "underfit", "overfit", "complex"]),
    ],
    "LLMs and Agents": [
        (2, "What is an LLM?", ["language", "transformer", "token", "predict", "text"]),
        (4, "What is function calling / tool use in an LLM agent?", ["tool", "function", "call", "json", "result"]),
    ],
}


def offline_topics():
    return list(BANK.keys())


def offline_question(topic, level, asked):
    options = [x for x in BANK[topic] if x[1] not in asked]
    if not options:
        return None
    best = min(options, key=lambda x: abs(x[0] - level))
    return best[1], best[2]


def offline_evaluate(keywords, answer):
    a = answer.lower()
    hits = [k for k in keywords if k in a]
    score = round(10 * len(hits) / len(keywords))
    missing = [k for k in keywords if k not in a]
    fb = "Good coverage." if not missing else "You missed ideas around: " + ", ".join(missing)
    return {"score": score, "feedback": fb, "model_answer": "Cover: " + ", ".join(keywords)}


# ---------------------------------------------------------------- LLM mode --
class Gemini:
    def __init__(self, api_key, material):
        from google import genai
        from google.genai import types
        self.client = genai.Client(api_key=api_key)
        self.types = types
        self.material = material[:12000]

    def _json(self, prompt):
        r = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=self.types.GenerateContentConfig(response_mime_type="application/json"),
        )
        return json.loads(r.text)

    def topics(self):
        src = f"MATERIAL:\n{self.material}" if self.material else "Subject: Artificial Intelligence (undergraduate course)."
        return self._json(
            f"{src}\n\nList 4 to 6 key topics a viva examiner would test. "
            'Return JSON: {"topics": ["..."]}'
        )["topics"]

    def question(self, topic, level, asked):
        src = f"MATERIAL:\n{self.material}\n\n" if self.material else ""
        return self._json(
            f"{src}You are a university viva examiner. Ask ONE question on the topic "
            f"'{topic}' at difficulty {level}/5 (1=basic definition, 5=deep/why/trade-off). "
            f"Do not repeat these: {asked}. Return JSON: {{\"question\": \"...\"}}"
        )["question"]

    def evaluate(self, topic, question, answer):
        src = f"MATERIAL:\n{self.material}\n\n" if self.material else ""
        return self._json(
            f"{src}You are a strict but fair viva examiner. Topic: {topic}.\n"
            f"Question: {question}\nStudent answer: {answer}\n"
            'Return JSON: {"score": 0-10 integer, "feedback": "one short line", '
            '"model_answer": "ideal answer in 1-2 lines"}'
        )


# ------------------------------------------------------------ agent logic ---
class VivaAgent:
    def __init__(self, llm=None):
        self.llm = llm
        self.level = 2                      # current difficulty (1-5)
        self.topics = llm.topics() if llm else offline_topics()
        self.scores = {t: [] for t in self.topics}   # memory: per-topic scores
        self.asked = []
        self.last_topic = None

    def pick_topic(self):
        """DECISION: unseen topics first, then the weakest topic (lowest average)."""
        unseen = [t for t in self.topics if not self.scores[t]]
        pool = unseen or sorted(self.topics, key=lambda t: sum(self.scores[t]) / len(self.scores[t]))
        for t in pool:
            if t != self.last_topic:
                return t
        return pool[0]

    def adapt_level(self, score):
        """DECISION: strong answer -> harder question, weak answer -> easier."""
        if score >= 7:
            self.level = min(5, self.level + 1)
        elif score <= 4:
            self.level = max(1, self.level - 1)

    def ask(self, topic):
        if self.llm:
            return self.llm.question(topic, self.level, self.asked), None
        return offline_question(topic, self.level, self.asked) or (None, None)

    def run(self):
        print(f"\nViva starting. {NUM_QUESTIONS} questions. Type 'skip' if you don't know.\n")
        history = []
        for i in range(1, NUM_QUESTIONS + 1):
            topic = self.pick_topic()
            q, kw = self.ask(topic)
            if q is None:                      # topic exhausted in offline bank
                self.scores[topic].append(5)
                continue
            self.asked.append(q)
            self.last_topic = topic
            print(f"Q{i} [{topic} | level {self.level}] {q}")
            ans = input("Your answer: ").strip()
            if ans.lower() in ("", "skip"):
                res = {"score": 0, "feedback": "Skipped.", "model_answer": ""}
            elif self.llm:
                res = self.llm.evaluate(topic, q, ans)
            else:
                res = offline_evaluate(kw, ans)
            score = int(res["score"])
            self.scores[topic].append(score)
            self.adapt_level(score)
            print(f"  Score: {score}/10 | {res['feedback']}")
            if res.get("model_answer"):
                print(f"  Ideal: {res['model_answer']}")
            print()
            history.append((topic, q, ans, score))
        self.report(history)

    def report(self, history):
        all_scores = [h[3] for h in history]
        overall = round(sum(all_scores) / len(all_scores), 1) if all_scores else 0
        avg = {t: round(sum(s) / len(s), 1) for t, s in self.scores.items() if s}
        weak = [t for t, v in sorted(avg.items(), key=lambda x: x[1]) if v < 6]
        ready = "READY" if overall >= 7 else "ALMOST" if overall >= 5 else "NEEDS WORK"
        lines = [f"# Viva Report\n", f"Overall: {overall}/10 -> **{ready}**\n", "## Topic scores"]
        lines += [f"- {t}: {v}/10" for t, v in avg.items()]
        lines.append("\n## Revise these first")
        lines += [f"- {t}" for t in weak] or ["- Nothing critical, keep practising."]
        text = "\n".join(lines)
        print("=" * 40 + "\n" + text + "\n" + "=" * 40)
        with open("viva_report.md", "w") as f:
            f.write(text)
        print("Report saved to viva_report.md")


if __name__ == "__main__":
    key = os.environ.get("GEMINI_API_KEY")
    material = ""
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8", errors="ignore") as f:
            material = f.read()
    llm = Gemini(key, material) if key else None
    print("Mode:", "Gemini (LLM)" if llm else "Offline question bank")
    VivaAgent(llm).run()
