import argparse
import csv
import time
import http.client
import json

# Define and parse command-line arguments at the beginning of the script
parser = argparse.ArgumentParser(description="Process some prompts.")
parser.add_argument('--limit-prompts', type=int, help='Limit the number of prompts to process')
args = parser.parse_args()

def read_prompts(csv_file):
    prompts = []
    with open(csv_file, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            if 'text' in row:  # Ensure the 'text' key exists
                prompts.append(row['text'])
            else:
                print(f"Skipping row: {row} - Missing 'text' key")
    return prompts[:args.limit_prompts] if args.limit_prompts else prompts

def send_prompt_to_model(prompt):
    start_time = time.time()
    url = "http://localhost:11434/api/generate"  # Update to the correct API endpoint
    headers = {
        "Content-Type": "application/json"
    }
    data = json.dumps({
        "model": "qwen2.5-coder:7b",
        "prompt": prompt
    })

    conn = http.client.HTTPConnection("localhost", 11434)
    try:
        conn.request("POST", "/api/generate", body=data, headers=headers)
        response = conn.getresponse()
        
        print(f"Response Status: {response.status}")
        print(f"Response Headers: {response.getheaders()}")

        output_text = ""
        for line in response:
            try:
                json_data = json.loads(line.decode('utf-8'))
                output_text += json_data.get('response', '') or ''
            except json.JSONDecodeError as e:
                print(f"JSONDecodeError: {e}")
        
        # Print the final concatenated response text
        print(f"Output Text: {output_text.strip()}")
    finally:
        conn.close()

    end_time = time.time()
    latency_seconds = end_time - start_time
    output_chars = len(output_text)
    output_words = len(output_text.split())
    return {
        'prompt_id': None,  # Assuming prompt IDs are not available in the prompt CSV
        'typo_level': None,  # Assuming typo levels are not available in the prompt CSV
        'category': None,  # Assuming categories are not available in the prompt CSV
        'latency_seconds': latency_seconds,
        'output_text': output_text,
        'output_chars': output_chars,
        'output_words': output_words
    }

def save_results(results, csv_file):
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['prompt_id', 'typo_level', 'category', 'latency_seconds', 'output_text', 'output_chars', 'output_words'])
        writer.writeheader()
        for result in results:
            writer.writerow(result)

def main():
    prompts = read_prompts('prompts.csv')
    results = []

    for prompt in prompts:
        result = send_prompt_to_model(prompt)
        results.append(result)

    save_results(results, 'local_results.csv')

if __name__ == "__main__":
    main()


