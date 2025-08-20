from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_correctness
from google import genai

# Initialize Gemini Pro
#genai.configure(api_key="AIzaSyBiPmdLNLHzw24OHGLBAhOsvk5QJ3vsEDQ")
#model = genai.GenerativeModel('gemini-2.0-flash')
client = genai.Client(api_key="AIzaSyBiPmdLNLHzw24OHGLBAhOsvk5QJ3vsEDQ")


# Sample data for RAG evaluation
data_samples = {
    'question': [
        'When was the first super bowl?',
        'Who won the most super bowls?',
        'What is the capital of France?',
        'What are the main ingredients of pizza?',
    ],
    'contexts': [
        [
            'The First AFL–NFL World Championship Game was an American football game played on January 15, 1967, at the Los Angeles Memorial Coliseum in Los Angeles,',
        ],
        [
            'The Green Bay Packers...Green Bay, Wisconsin.',
            'The Packers compete...Football Conference',
            'The New England Patriots have won the Super Bowl a record six times.',
        ],
        [
            'Paris is the capital and most populous city of France.',
        ],
        [
            'Traditional pizza dough is made with flour, water, salt, and yeast.',
            'The most common toppings include tomato sauce and mozzarella cheese.',
        ],
    ],
    'ground_truth': [
        'The first Super Bowl was held on January 15, 1967.',
        'The New England Patriots have won the Super Bowl a record six times.',
        'Paris.',
        'The main ingredients of traditional pizza dough are flour, water, salt, and yeast. Common toppings are tomato sauce and mozzarella cheese.',
    ]
}

def generate_answer(question: str, contexts: list[str]) -> str:
    """Generates an answer using Gemini Pro based on the provided context."""
    prompt = f"""Answer the following question based on the provided context:
    Question: {question}
    Context: {contexts}
    Answer:"""
    response = model.generate_content(prompt)
    return response.text

# Generate answers using Gemini Pro
generated_answers = []
for question, contexts in zip(data_samples['question'], data_samples['contexts']):
    answer = generate_answer(question, contexts)
    generated_answers.append(answer)

# Create a Ragas-compatible dataset
eval_data = {
    'question': data_samples['question'],
    'answer': generated_answers,
    'contexts': data_samples['contexts'],
    'ground_truth': data_samples['ground_truth']
}
dataset = Dataset.from_dict(eval_data)

# Evaluate using Ragas
score = evaluate(dataset, metrics=[faithfulness, answer_correctness])

# Print the evaluation scores
print(score)

# Convert scores to a Pandas DataFrame (optional)
df = score.to_pandas()
print("\nEvaluation DataFrame:")
print(df)

# Save the scores to a CSV file (optional)
df.to_csv('gemini_ragas_scores.csv', index=False)
print("\nScores saved to gemini_ragas_scores.csv")