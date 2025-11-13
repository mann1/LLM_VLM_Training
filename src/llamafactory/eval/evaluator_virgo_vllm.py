import os
import math
import json
import orjson
import torch
import logging
from typing import Any, Dict, List, Optional
import numpy as np

from tqdm import tqdm, trange
from transformers.utils import cached_file
from transformers import pipeline

from ..extras.constants import CHOICES, SUBJECTS
from ..extras.logging import get_logger
from ..hparams import get_eval_args
from .aoai_batch_metrics import AOAI_batch_metrics
from .metrics_prompts import METRICS
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

MAX_TRAIN_FILE_SIZE_bytes=1610612736 

class Evaluator:
    def __init__(self, args: Optional[Dict[str, Any]] = None) -> None:
        self.model_args, self.data_args, self.eval_args, finetuning_args = get_eval_args(args)
        if self.model_args.adapter_name_or_path:
            self.model = LLM(model=self.model_args.model_name_or_path,
                            tokenizer=self.model_args.model_name_or_path,
                            gpu_memory_utilization=0.85,
                            tensor_parallel_size=torch.cuda.device_count(),
                            trust_remote_code=self.model_args.trust_remote_code,
                            enable_chunked_prefill=self.model_args.enable_chunked_prefill,
                            max_model_len=7000,
                            enable_lora=True)
        else:
            self.model = LLM(model=self.model_args.model_name_or_path,
                            tokenizer=self.model_args.model_name_or_path,
                            gpu_memory_utilization=0.85,
                            tensor_parallel_size=torch.cuda.device_count(),
                            trust_remote_code=self.model_args.trust_remote_code,
                            max_model_len=7000,
                            enforce_eager=True,
                            enable_chunked_prefill=self.model_args.enable_chunked_prefill)
        self.sampling_params = SamplingParams(temperature=self.eval_args.temperature, seed=42, max_tokens=self.eval_args.max_new_tokens)
        self.tokenizer = self.model.get_tokenizer()

    def eval(self):
        with open(os.path.join(self.data_args.dataset_dir, self.eval_args.task), "r") as eval_input_file:
            questions = json.load(eval_input_file)
        self.run_eval("test", questions)

    def get_substring_between(self, text, start_substring, end_substring):
        try:
            # Find the start and end indices of the substrings
            start_index = text.index(start_substring) + len(start_substring)
            end_index = text.index(end_substring, start_index)
            
            # Extract and return the substring between the start and end indices
            return text[start_index:end_index]
        except ValueError:
            # Return an empty string if the substrings are not found
            return ""

    def run_eval(self, cat_name, questions) -> dict():
        if self.eval_args.sample_size and self.eval_args.sample_size < len(questions):
            questions = np.random.choice(questions, size=self.eval_args.sample_size, replace=False, p=None).tolist()
            logger.info(f"Subsample size: {len(questions)}")
        else:
            logger.info(f"Using full dataset: {len(questions)}")
        answers_file = os.path.join(self.eval_args.output_dir, cat_name + "_" + self.eval_args.answers_file)
        ans_file = open(answers_file, "w")
        labels = dict()
        batch_messages = []
        request_id = 0
        # Process each eval question
        if self.eval_args.input_format == "sharegpt":
            for line in tqdm(questions):
                if line["type"] == "positive":
                    line["id"] = request_id
                    messages = [
                        {"role": "system", "content": line["system"]},
                        {"role": "user", "content": line["conversations"][0]["value"]}, 
                    ]
                    batch_messages.append(messages)
                    labels[str(request_id)] = dict()
                    labels[str(request_id)]['conversations'] = [
                        {"from": "system", "value": line["system"]},
                        {"from": "human", "value": line["conversations"][0]["value"]}
                    ]
                    labels[str(request_id)]['label'] = line["conversations"][1]["value"]
                    request_id += 1
                
                if len(line["conversations"]) > 2:
                    messages = [
                        {"role": "system", "content": line["system"]},
                        {"role": "user", "content": line["conversations"][0]["value"]},
                        {"role": "assistant", "content": line["conversations"][1]["value"]},
                        {"role": "user", "content": line["conversations"][2]["value"]}
                    ]
                    batch_messages.append(messages)
                    labels[str(request_id)] = dict()
                    labels[str(request_id)]['conversations'] = [ 
                        {"from": "system", "value": line["system"]},
                        {"from": "human", "value": line["conversations"][0]["value"]},
                        {"from": "gpt", "value": line["conversations"][1]["value"]},
                        {"from": "human", "value": line["conversations"][2]["value"]}
                    ]
                    labels[str(request_id)]['label'] = line["conversations"][3]["value"]
                    request_id += 1
        elif self.eval_args.input_format == "alpaca":
            for line in tqdm(questions):
                line["id"] = request_id           
                messages = [
                    {"role": "system", "content": line["system"]},
                    {"role": "user", "content": line["instruction"] + '\n' + line["input"]}, 
                ]
                labels[str(request_id)] = dict()
                labels[str(request_id)]['conversations'] = [
                    {"from": "system", "value": line["system"]},
                    {"from": "human", "value": line["instruction"] + '\n' + line["input"]}
                ]
                labels[str(request_id)]['label'] = line["output"]
                batch_messages.append(messages)
                request_id += 1
        else:
            logger.error("Unsupported input data schema. The supported formats are: sharegpt and alpaca\n")
        marked_input_file = os.path.join(self.eval_args.output_dir, "test_data_id.json")
        with open(marked_input_file, 'w') as file1:
            json.dump(questions, file1, indent=2)
        messages = self.tokenizer.apply_chat_template(batch_messages, tokenize=False, add_generation_prompt=True)
        logger.info(f"Generating Response, total length: {len(messages)}\n")
        
        # Generate responses
        outputs = []
        for batch_index in range(0, len(messages), self.eval_args.batch_size):
            logger.info(f"Generating batch: {batch_index} ...\n")
            if batch_index + self.eval_args.batch_size > len(messages):
                batch_messages = messages[batch_index: ]
            else:
                batch_messages = messages[batch_index: batch_index+self.eval_args.batch_size]
        
            if self.model_args.adapter_name_or_path:
                outputs += self.model.generate(batch_messages, self.sampling_params, 
                                               lora_request=LoRARequest("default", 1, self.model_args.adapter_name_or_path[0]))
            else:
                outputs += self.model.generate(batch_messages, self.sampling_params)
        # Single output
        # system_write = "You are a helpful AI assistant whose role involves writing patent sections using an Inventor Disclosure, section outlines, and provided instructions. Please structure your response into two main sections: Thought and Output using the specified format: <think> Thought section </think> Output section. In the Thought section, detail your reasoning process in steps. In the Output section, based on steps from the Thought section, systematically present the final writing that you deem correct. The Output section should be logical, accurate with respect to the information provided to you."
        # system_outline = "You're an effective AI assistant whose job is to compose patent outlines using the Inventor Disclosure and instructions."
        # user = "Develop an outline for a patent using the provided Inventor Disclosure, starting with a planning phase concerning the effective use of this Inventor Disclosure for outline creation. Format the output as JSON, example: { Section-1: points and details, Section-2: points and details, ... Section-n: points and details }."
    
        # prompt = user + test_inventor_disclosure
        # single_message = [            
        #             {"role": "system", "content": system_outline},
        #             {"role": "user", "content": prompt}, 
        #         ]
        # messages = self.tokenizer.apply_chat_template([single_message], tokenize=False, add_generation_prompt=True)
        # single_output = self.model.generate(messages, self.sampling_params)
        # print("----")
        # try: 
        #     outlines = orjson.loads(single_output[0].outputs[0].text)
        # except:
        #     string_tag = "</think>\n\n"
        #     index = single_output[0].outputs[0].text.find(string_tag)
        #     raw_outlines = single_output[0].outputs[0].text[index+len(string_tag):]
        #     outlines = orjson.loads(raw_outlines)
        # print(outlines)
        # for key, value in outlines.items():
        #     user = "The task requires developing a comprehensive patent section based on the specified Outline and the Inventor Disclosure. Begin by interpreting the section's objectives from the Outline and integrate the relevant information from the Inventor Disclosure to faithfully create the section."
        #     outline = "<Outline>\n" + value + "\n</Outline>\n\n"
        #     prompt = user + outline + test_inventor_disclosure
        #     single_message = [            
        #             {"role": "system", "content": system_write},
        #             {"role": "user", "content": prompt}, 
        #         ]
        #     messages = self.tokenizer.apply_chat_template([single_message], tokenize=False, add_generation_prompt=True)
        #     writer_output = self.model.generate(messages, self.sampling_params)
        #     print(writer_output[0].outputs[0].text)
        # print("----")
        
        # Post-process responses
        index = 0
        dpo_data = []
        kto_data = []
        for output in outputs:
            temp = dict()
            prompt = output.prompt
            response = output.outputs[0].text
            groundtruth = labels[str(output.request_id)]['label']
            # Filter out negative answers for DPO and KTO
            
            temp['conversations'] = labels[str(output.request_id)]['conversations'][1:]
            temp['system'] = labels[str(output.request_id)]['conversations'][0]['value']
            temp['chosen'] = {"from": "gpt", "value": groundtruth}
            temp['rejected'] = {"from": "gpt", "value": response}
            temp['id'] = output.request_id
            dpo_data.append(temp)

            kto_temp_true = dict()
            kto_temp_true['conversations'] = labels[str(output.request_id)]['conversations'][1:]
            kto_temp_true['conversations'].append({"from": "gpt", "value": groundtruth})
            kto_temp_true['kto_tag'] = True
            kto_temp_true['system'] = labels[str(output.request_id)]['conversations'][0]['value']
            kto_temp_true['id'] = output.request_id
            kto_data.append(kto_temp_true)

            kto_temp_false = dict()
            kto_temp_false['conversations'] = labels[str(output.request_id)]['conversations'][1:]
            kto_temp_false['conversations'].append({"from": "gpt", "value": response})
            kto_temp_false['kto_tag'] = False
            kto_temp_false['system'] = labels[str(output.request_id)]['conversations'][0]['value']
            kto_temp_false['id'] = output.request_id
            kto_data.append(kto_temp_false)

            ans_file.write(json.dumps({
                                    "prompt": prompt,
                                    "response": response,
                                    "groundtruth": groundtruth,
                                    "id": output.request_id})+"\n")
            if index % 20 == 0:
                logger.info("prompt:\n {} \nModel Response:\n {}\nGroundtruth:\n {}\n".format(prompt, response, groundtruth))
                ans_file.flush()
            index += 1
        # end for
        ans_file.close()
        
        dpo_file = os.path.join(self.eval_args.output_dir, "dpo_train_" + self.eval_args.answers_file)
        with open(dpo_file, 'w') as file:
            json.dump(dpo_data, file, indent=2)

        kto_file = os.path.join(self.eval_args.output_dir, "kto_train_" + self.eval_args.answers_file)
        with open(kto_file, 'w') as file:
            json.dump(kto_data, file, indent=2)

        if self.eval_args.compute_metrics:
            summary = compute_metrics(self.eval_args, cat_name, answers_file, dpo_data, kto_data, questions)
        else:
            summary = None
        return summary
        
def train_file_validation(file_name: str, data: list, output_dir: str, output_file_name: str):
    batch_file_number = math.ceil(os.path.getsize(file_name) / MAX_TRAIN_FILE_SIZE_bytes)
    if batch_file_number > 1:
        LOGGER.info(f"Batch file: {int(os.path.getsize(file_name)/1024/1024)} larger than limit {int(MAX_TRAIN_FILE_SIZE_bytes/1024/1024)} MB, need to split it into: {batch_file_number}.")
        train_files = []
        chunk_size = len(data) // batch_file_number
        LOGGER.info(f"Length of dataset: {len(data)}. Chunk Size: {chunk_size}")
        for i in range(batch_file_number):
            train_file_name = os.path.join(output_dir, output_file_name.split(".")[0]+f"_train_{i+1}.json")
            with open(train_file_name, 'wb') as train_file:
                if (i+1)*chunk_size < len(data):
                    train_file.write(orjson.dumps(data[i*chunk_size:(i+1)*chunk_size], option=orjson.OPT_INDENT_2))
                else:
                    train_file.write(orjson.dumps(data[i*chunk_size:], option=orjson.OPT_INDENT_2))

def compute_metrics(args, cat_name, answers_file, dpo_data, kto_data, questions):
    summary = dict()
    eval_rsts = []
    for key, value in METRICS.items():
        metrics_obj = AOAI_batch_metrics(args, key, value, answers_file)
        eval_rsts.append(metrics_obj.calc_aoai_metrics(cat_name, summary))
    negative_id = []
    for eval_rst in eval_rsts:
        for k,v in eval_rst.items():
            if v < 3 and (not k in negative_id):
                negative_id.append(int(k))
    positive_id = []
    for eval_rst in eval_rsts:
        for k,v in eval_rst.items():
            if v >= 4 and (not k in positive_id):
                positive_id.append(int(k))

    data_type = ["filtered_dpo", "filtered_kto"]
    index = 0
    for data in [dpo_data, kto_data]:
        data_results = []
        for item in data:
            if int(item["id"]) in negative_id:
                if "chosen" in item.keys():
                    data_results.append(item)
                elif "chosen" not in item.keys() :
                    data_results.append(item)
                else:
                    continue
        results_data_file = os.path.join(args.output_dir, args.answers_file.split(".")[0] + f"_{data_type[index]}.json")
        with open(results_data_file, 'w') as file:
            json.dump(data_results, file, indent=2)
        train_file_validation(results_data_file, data_results, args.output_dir, args.answers_file.split(".")[0] + f"_{data_type[index]}.json")
        index += 1
    
    filtered_sft = []
    for item in questions:
        if "id" in item.keys() and int(item["id"]) in negative_id:
            filtered_sft.append(item)
    filtered_sft_file = os.path.join(args.output_dir, f"negative_sft.json")
    with open(filtered_sft_file, 'w') as file:
        json.dump(filtered_sft, file, indent=2)
    train_file_validation(filtered_sft_file, filtered_sft, args.output_dir, f"negative_sft.json")

    positive_sft = []
    for item in questions:
        if "id" in item.keys() and int(item["id"]) in positive_id:
            positive_sft.append(item)
    positive_sft_file = os.path.join(args.output_dir, f"positive_sft.json")
    with open(positive_sft_file, 'w') as file:
        json.dump(positive_sft, file, indent=2)

    return summary

def run_eval() -> None:
    print(Evaluator().eval())
