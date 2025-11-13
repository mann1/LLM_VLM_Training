import os
import math
import json
import time
import datetime
import logging
import orjsonl
import jsonlines
import statistics

from ..extras.logging import get_logger
import matplotlib.pyplot as plt
from tqdm.asyncio import tqdm
from openai import AzureOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
MAX_BATCH_FILE_SIZE_bytes = 170000000

class AOAI_batch_gpt():
    def __init__(self, args, questions: list):
        self.args = args
        self.data=questions 
        self.batch_file_name = "aoai_batch_request.jsonl"
        token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
        self.client = AzureOpenAI(
            azure_ad_token_provider=token_provider,  
            api_version=self.args.gpt_api_version,
            azure_endpoint=f"https://{self.args.gpt_resource_name}.openai.azure.com"
        )
        self.groundtruth_patent = {}
        self.create_batch()
    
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
            system_message = item["system"]
            prompt = item['conversations'][0]['value']
            message = [
                    { "role": "system", "content": system_message},
                    { "role": "user", "content": prompt},
            ]
            task = {
                "custom_id": f"patent_{index}",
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
            tasks.append(task)
            self.groundtruth_patent[f"patent_{index}"] = item['conversations'][1]['value']
            index += 1

        self.batch_file = os.path.join("/tmp", self.batch_file_name)
        # The maximum allowed size is 200000000 bytes
        with jsonlines.open(self.batch_file, mode="w") as writer:
            writer.write_all(tasks)
        self.batch_file_validation()
        
    def batch_file_validation(self):
        batch_file_number = math.ceil(os.path.getsize(self.batch_file) / MAX_BATCH_FILE_SIZE_bytes)
        if batch_file_number > 1:
            logger.info(f"Batch file: {int(os.path.getsize(self.batch_file)/1024/1024)} larger than limit {int(MAX_BATCH_FILE_SIZE_bytes/1024/1024)} MB, need to split it into: {batch_file_number}.")
            tasks = orjsonl.load(self.batch_file)
            new_batch_file_path = os.path.join("/tmp", "split")
            os.makedirs(new_batch_file_path, exist_ok=True)
            batch_files = []
            chunk_size = len(tasks) // batch_file_number
            for i in range(batch_file_number):
                new_batch_file = os.path.join(new_batch_file_path ,f"chunk{i}_"+self.batch_file_name)
                with jsonlines.open(new_batch_file, mode="w") as writer:
                    if (i+1)*chunk_size < len(tasks):
                        writer.write_all(tasks[i*chunk_size:(i+1)*chunk_size])
                    else:
                        writer.write_all(tasks[i*chunk_size:])
                batch_files.append(new_batch_file)
            self.batch_file = batch_files
        else:
            self.batch_file = [self.batch_file]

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
        self.batch_output_file_id = batch_response.output_file_id
        raw_responses = file_response.text.strip().split('\n')
        return raw_responses
    
    def delete_batch_files(self, batch_file_id):
        # List all files and Delete batch file
        try:
            files = self.client.files.list()
        except Exception as e:
            logger.warning(f"Failed to list files: {e}")
            return

        # Iterate through the files and delete them
        for file in files.data:
            try:
                if batch_file_id == file.id or self.batch_output_file_id == file.id:
                    self.client.files.delete(file.id)
                    logger.info(f"Deleted file {file.id}")
            except Exception as e:
                logger.warning(f"Failed to delete file {file.id}: {e}")

    def run_batch(self):
        """
        Execute batch work flow.

        Args:

        Returns:
            list: raw JSON responses from the batch job output.
        """
        logger.info(f"Uploading batch file to AOAI Batch API: {self.batch_file}")
        raw_responses = []
        for batch_file_req in self.batch_file:
            while True:
                try:
                    batch_file = self.client.files.create(file=open(batch_file_req, "rb"), purpose="batch")
                except Exception as e:
                    logger.warning(f"Batch file upload error: {e}")
                    continue
                break
            self.track_batch_file_upload_status(batch_file.id)
            batch_response = self.client.batches.create(input_file_id=batch_file.id, endpoint="/chat/completions", completion_window="24h")
            self.track_batch(batch_response.id)
            raw_response = self.retrieve_batch_raw_output(batch_response.id)
            self.delete_batch_files(batch_file.id)
            raw_responses += raw_response
        return raw_responses

    def post_process(self):
        """
        Compute the each AOAI metrics based on FT model's response 

        Args:
            cat_name (str): category name when doing multi-category process, default "
            summary(dict): a summary of the performance of all category.

        outputs:
            a results file and score distribution of each metrics.
        """
        raw_responses = self.run_batch()
        
        answers_file = os.path.join(self.args.output_dir, "gpt_test_" + self.args.answers_file)
        ans_file = open(answers_file, "w")
        for raw_response in tqdm(raw_responses):
            json_response = json.loads(raw_response)  
            processed_responses = json_response["response"]["body"]["choices"][0]["message"].get("content","")
            groundtruth = self.groundtruth_patent[json_response['custom_id']]
            ans_file.write(json.dumps({
                                    "response": processed_responses,
                                    "groundtruth": groundtruth,
                                    "id": json_response['custom_id']})+"\n")
            ans_file.flush()
        ans_file.close()
        
        return answers_file
        
