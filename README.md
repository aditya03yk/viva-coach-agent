# Viva Coach Agent
CIA-3 | BTAM531 - Artificial Intelligence

An adaptive AI examiner that conducts a mock viva for the student.

## Agent design
- **Perceive:** student's answers, optional study material / project code
- **Decide:** picks the weakest topic next; raises difficulty on strong answers, lowers on weak ones
- **Act:** asks question, scores answer (0-10), gives feedback + ideal answer, writes `viva_report.md`
- **Memory:** per-topic score history within the session
- **LLM layer:** Gemini generates questions from the student's own file and evaluates answers

## Run
```
pip install -r requirements.txt
export GEMINI_API_KEY="your_key"      # Windows: set GEMINI_API_KEY=your_key
python viva_agent.py                  # general AI viva
python viva_agent.py mycode.py        # viva on your own project/notes
```
Without a key it runs offline with a built-in question bank and keyword scoring.
