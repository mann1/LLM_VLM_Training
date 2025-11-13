import os
import json
import time
import datetime
import orjsonl
import jsonlines
import statistics

from ..extras.logging import get_logger
import matplotlib.pyplot as plt
from tqdm.asyncio import tqdm
from openai import AzureOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

logger = get_logger(__name__)

class AOAI_batch_metrics():
    def __init__(self, args,  metrics: str, system_message: str, answers_file: str):
        self.args = args
        self.metrics = metrics
        self.data=orjsonl.load(answers_file)
        self.system_message = system_message
        self.batch_file_name = "aoai_batch_request.jsonl"
        token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
        self.client = AzureOpenAI(
            azure_ad_token_provider=token_provider,  
            api_version=self.args.gpt_api_version,
            azure_endpoint=f"https://{self.args.gpt_resource_name}.openai.azure.com"
        )
    
    def create_batch(self):
        """
        Create batch prompt file from self.data.
        The custom_id has been assigned to the question_id for better alignment
        """
        
        
        logger.info(f"Creating batch files. Total samples: {len(self.data)}")
        tasks = []
        # Gather results from all asynchronous tasks
        index = 1
        for item in tqdm(self.data):
            answer  = item['response'] 
            if self.metrics == "groundedness":
                groundtruth = item['groundtruth']
                prompt = f"""Here is the Groundtruth: {groundtruth}.\n Please provide feedback and score for the ANSWER: {answer}. If there is anything in the ANSWER you are not sure, or not provided in the Groundtruth, do not provide feedback on it and do not score it."""
            else:
                question = item['prompt']
                prompt = f"""Here is the QUESTION: {question}.\n Please provide relevance feedback and score for the ANSWER: {answer}."""
            
            message = [
                    { "role": "system", "content":  self.system_message},
                    { "role": "user", "content": prompt},
                ]

            task = {
                "custom_id": f"""{item["question_id"]}""",
                "method": "POST",
                "url": "/chat/completions",
                "body": {
                    # This is what you would have in your Chat Completions API call
                    "model": self.args.gpt_deployment_name,
                    "temperature": 0.1,
                    "top_p": 0.1,
                    "messages": message
                }
            }
            index += 1
            tasks.append(task)

        self.batch_file = os.path.join(self.args.save_dir, self.batch_file_name)
        # The maximum allowed size is 200000000 bytes
        with jsonlines.open(self.batch_file, mode="w") as writer:
            writer.write_all(tasks)

    def track_batch_file_upload_status(self, file_id):
        """
        Track the status of the file upload until it is processed.

        Args:
            file_id (str): The ID of the file to track.
        """
        status = "pending"
        while status != "processed":
            time.sleep(30)
            file_response = self.client.files.retrieve(file_id)
            status = file_response.status
            logger.info(f"{datetime.datetime.now()} File Id: {file_id}, Status: {status}")

    def track_batch(self, batch_id):
        """
        Track the status of the batch excution until it is completed.

        Args:
            batch_id (str): The ID of the file to track.
        """
        status = "validating"
        while status not in ("completed", "failed", "canceled"):
            time.sleep(60)
            batch_response = self.client.batches.retrieve(batch_id)
            status = batch_response.status
            logger.info(f"{datetime.datetime.now()} Batch Id: {batch_id},  Status: {status}")

    def retrieve_batch_raw_output(self, batch_id):
        """
        Retrieve the output of the completed batch job.

        Args:
            batch_id (str): The ID of the batch job.

        Returns:
            list: A list of JSON responses from the batch job output.
        """
        batch_response = self.client.batches.retrieve(batch_id)
        file_response = self.client.files.content(batch_response.output_file_id)
        raw_responses = file_response.text.strip().split('\n')
        return raw_responses

    def run_batch(self):
        """
        Execute batch work flow.

        Args:

        Returns:
            list: raw JSON responses from the batch job output.
        """
        self.create_batch()
        batch_file = self.client.files.create(file=open(self.batch_file, "rb"), purpose="batch")
        self.track_batch_file_upload_status(batch_file.id)
        batch_response = self.client.batches.create(input_file_id=batch_file.id, endpoint="/chat/completions", completion_window="24h")
        self.track_batch(batch_response.id)
        raw_responses = self.retrieve_batch_raw_output(batch_response.id)
        return raw_responses

    def calc_aoai_metrics(self, cat_name: str, summary: dict):
        """
        Compute the each AOAI metrics based on FT model's response 

        Args:
            cat_name (str): category name when doing multi-category process, default "
            summary(dict): a summary of the performance of all category.

        outputs:
            a results file and score distribution of each metrics.
        """
        raw_responses = self.run_batch()
        final_results = []
        score_list = []
        parsed_res = dict()

        for raw_response in tqdm(raw_responses):
            json_response = json.loads(raw_response)  
            gpt_feedback = json_response["response"]["body"]["choices"][0]["message"].get("content","")
            start_idx = gpt_feedback.find("[")
            end_idx = gpt_feedback.find("]")
            num_string =gpt_feedback[start_idx + 1 : end_idx]
            try:
                if num_string.isdigit():
                    score = int(num_string)
                else:
                    score = float(num_string)
            except ValueError:
                score = 0
            parsed_res[json_response["custom_id"]] = [gpt_feedback, score]
            score_list.append(score)

        for item in tqdm(self.data):
            if item['question_id'] in parsed_res:
                item['feedback'] = parsed_res[item['question_id']][0]
                item['score'] = parsed_res[item['question_id']][1]
                final_results.append(item)
            else:
                logger.warning(f"Question ID: {item['question_id']} not found in the parsed results")

        output_file = os.path.join(self.args.save_dir, self.args.answers_file.split(".")[0] + f"_{self.metrics}_{cat_name}.json") 
        with open(output_file, "w") as f:
            json.dump(final_results, f, indent=4, sort_keys=False, ensure_ascii=False)
        logger.info(f"Average {self.metrics} Score: {statistics.fmean(score_list)}")
        logger.info(f"Max {self.metrics} Score: {max(score_list)}")
        logger.info(f"Min {self.metrics} Score: {min(score_list)}")
        summary[self.metrics] = statistics.fmean(score_list)
        # Create the histogram
        plt.hist(score_list, bins=5)
        # Add labels and display the plot
        plt.xlabel(f'Values, Average {self.metrics} score: {statistics.fmean(score_list)}')
        plt.ylabel('Frequency')
        plt.title(f'Histogram of {self.metrics} Scores')
        plt.show()
        figure_file = os.path.join(self.args.save_dir, f"{self.metrics}_{cat_name}.png")
        plt.savefig(figure_file)
        plt.close()