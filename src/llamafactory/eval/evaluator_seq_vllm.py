import os
import math
import json
import orjson
import orjsonl
import torch
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import ast
import statistics
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from dataclasses import dataclass

from tqdm import tqdm
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

from ..extras.constants import CHOICES, SUBJECTS
from ..extras.logging import get_logger
from ..hparams import get_eval_args


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

MAX_TRAIN_FILE_SIZE_bytes = 1610612736


@dataclass
class EvalRequest:
    """Data class for evaluation request."""
    request_id: int
    task: str
    messages: List[Dict]
    prompt_data: Any
    label: str
    system: str
    user_content: str 


class MessageProcessor:
    """Handles message processing for different tasks."""
    
    def __init__(self, processor: AutoProcessor, data_dir: str):
        self.processor = processor
        self.data_dir = data_dir
    
    def process_image_task(self, line: Dict, request_id: int) -> Tuple[Any, Dict]:
        """Process tasks that require images (e.g., hpump)."""
        image_path = line.get("images", [None])[0]
        if not image_path:
            logger.warning(f"No image path found for pump task at request_id {request_id}")
            raise ValueError("Missing image path for pump task")
        
        # Handle relative or absolute paths
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.data_dir, image_path)
        
        if not os.path.exists(image_path):
            logger.error(f"Image not found: {image_path}")
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Prepare messages with image
        user_content = [
            {"type": "image", "image": image_path},
            {"type": "text", "text": line['conversations'][0]['value']},
        ]
        messages = [
            {"role": "system", "content": line["system"]},
            {"role": "user", "content": user_content}
        ]
        
        # Process for vLLM
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        mm_data = {}
        if image_inputs is not None:
            mm_data['image'] = image_inputs
        if video_inputs is not None:
            mm_data['video'] = video_inputs
        
        prompt_data = {
            'prompt': text,
            'multi_modal_data': mm_data,
        }
        
        return messages, prompt_data
    
    def process_text_task(self, line: Dict) -> Tuple[List[Dict], List[Dict]]:
        """Process text-only tasks (e.g., air compressor)."""
        messages = [
            {"role": "system", "content": line["system"]},
            {"role": "user", "content": line["conversations"][0]["value"]}, 
        ]
        return messages, messages
    
    def prepare_eval_request(self, line: Dict, request_id: int) -> EvalRequest:
        """Prepare a complete evaluation request."""
        task = line.get("task", "")
        
        if task == "hpump":
            messages, prompt_data = self.process_image_task(line, request_id)
        else:
            messages, prompt_data = self.process_text_task(line)
        
        return EvalRequest(
            request_id=request_id,
            task=task,
            messages=messages,
            prompt_data=prompt_data,
            label=line["conversations"][1]["value"],
            system=line["system"],
            user_content=line["conversations"][0]["value"]
        )


class Evaluator:
    """Main evaluator class for model inference and evaluation."""
    
    def __init__(self, args: Optional[Dict[str, Any]] = None) -> None:
        self.model_args, self.data_args, self.eval_args, finetuning_args = get_eval_args(args)
        
        # Initialize vLLM model
        self._initialize_model()
        
        # Initialize processor and message handler
        self.processor = AutoProcessor.from_pretrained(
            self.model_args.model_name_or_path, 
            cache_dir=self.model_args.cache_dir
        )
        self.message_processor = MessageProcessor(self.processor, self.data_args.dataset_dir)
    
    def _initialize_model(self):
        """Initialize vLLM model with proper configuration."""
        from vllm import LLM, SamplingParams
        
        num_gpus = torch.cuda.device_count()
        logger.info(f"Detected {num_gpus} GPUs for vLLM tensor parallelism")
        
        self.model = LLM(
            model=self.model_args.model_name_or_path,
            tokenizer=self.model_args.model_name_or_path,
            gpu_memory_utilization=0.85,
            tensor_parallel_size=1,
            trust_remote_code=self.model_args.trust_remote_code,
            enable_chunked_prefill=self.eval_args.enable_chunked_prefill,
            max_model_len=12000,
            limit_mm_per_prompt={"video": 0},
            enable_expert_parallel=True,
            dtype="bfloat16"  # Enable Flash Attention 2 with bfloat16 for H100/A100 GPUs
        )
        
        self.sampling_params = SamplingParams(
            temperature=self.eval_args.temperature,
            seed=42,
            max_tokens=self.eval_args.max_new_tokens,
            skip_special_tokens=False
        )
        self.tokenizer = self.model.get_tokenizer()

    def eval(self):
        """Main evaluation entry point."""
        with open(os.path.join(self.data_args.dataset_dir, self.eval_args.task), "r") as eval_input_file:
            questions = json.load(eval_input_file)
        self.run_eval("test", questions)

    def _prepare_eval_requests(self, questions: List[Dict]) -> Tuple[List[EvalRequest], List[Any]]:
        """Prepare all evaluation requests from questions."""
        eval_requests = []
        prompt_buffer = []
        
        for request_id, line in enumerate(tqdm(questions, desc="Preparing requests")):
            line["id"] = request_id
            
            try:
                eval_req = self.message_processor.prepare_eval_request(line, request_id)
                eval_requests.append(eval_req)
                prompt_buffer.append(eval_req.prompt_data)
            except (ValueError, FileNotFoundError) as e:
                logger.error(f"Failed to process request {request_id}: {e}")
                continue
        
        return eval_requests, prompt_buffer
    
    def _format_prompts_for_generation(self, prompt_buffer: List[Any], has_images: bool) -> List[Any]:
        """Format prompts based on whether they contain images."""
        if not has_images:
            # Text-only: apply chat template
            return self.tokenizer.apply_chat_template(
                prompt_buffer, 
                tokenize=False, 
                add_generation_prompt=True
            )
        else:
            # Image tasks: use pre-formatted prompts
            return prompt_buffer
    
    def _generate_responses(self, input_messages: List[Any]) -> List:
        """Generate responses in batches."""
        outputs = []
        batch_size = self.eval_args.batch_size
        
        for batch_idx in range(0, len(input_messages), batch_size):
            logger.info(f"Generating batch {batch_idx // batch_size + 1}/{(len(input_messages) + batch_size - 1) // batch_size}")
            
            batch_end = min(batch_idx + batch_size, len(input_messages))
            batch_messages = input_messages[batch_idx:batch_end]
            
            batch_outputs = self.model.generate(batch_messages, self.sampling_params)
            outputs.extend(batch_outputs)
        
        return outputs
    
    def _save_results(self, outputs: List, eval_requests: List[EvalRequest], 
                      answers_file: str) -> Tuple[List[Dict], List[Dict]]:
        """Save evaluation results and prepare DPO/KTO data."""
        dpo_data = []
        kto_data = []
        
        with open(answers_file, "w") as ans_file:
            for idx, output in enumerate(outputs):
                request = eval_requests[int(output.request_id)]
                response = output.outputs[0].text
                
                # Save answer
                ans_file.write(json.dumps({
                    "prompt": output.prompt,
                    "task": request.task,
                    "response": response,
                    "groundtruth": request.label,
                    "id": output.request_id
                }) + "\n")
                
                # Log sample outputs
                if idx % 20 == 0:
                    logger.info(f"Sample {idx}:\nPrompt: {output.prompt}...\n"
                              f"Response: {response}...\n"
                              f"Groundtruth: {request.label}...\n")
                
                # Prepare DPO data
                dpo_data.append({
                    'conversations': [{"from": "human", "value": request.user_content}],
                    'system': request.system,
                    'chosen': {"from": "gpt", "value": request.label},
                    'rejected': {"from": "gpt", "value": response},
                    'id': output.request_id
                })
                
                # Prepare KTO data (positive and negative examples)
                kto_data.extend([
                    {
                        'conversations': [
                            {"from": "human", "value": request.user_content},
                            {"from": "gpt", "value": request.label}
                        ],
                        'kto_tag': True,
                        'system': request.system,
                        'id': output.request_id
                    },
                    {
                        'conversations': [
                            {"from": "human", "value": request.user_content},
                            {"from": "gpt", "value": response}
                        ],
                        'kto_tag': False,
                        'system': request.system,
                        'id': output.request_id
                    }
                ])
        
        return dpo_data, kto_data

    def run_eval(self, cat_name: str, questions: List[Dict]) -> Optional[Dict]:
        """Run evaluation on the provided questions."""
        # Sample if needed
        if self.eval_args.sample_size and self.eval_args.sample_size < len(questions):
            questions = np.random.choice(
                questions, 
                size=self.eval_args.sample_size, 
                replace=False
            ).tolist()
            logger.info(f"Subsample size: {len(questions)}")
        else:
            logger.info(f"Using full dataset: {len(questions)}")
        
        # Prepare output files
        answers_file = os.path.join(
            self.eval_args.output_dir, 
            f"{cat_name}_{self.eval_args.answers_file}"
        )
        
        # Check input format
        if self.eval_args.input_format != "sharegpt":
            logger.error("Unsupported input data schema. Only 'sharegpt' format is supported.")
            return None
        
        # Prepare evaluation requests
        eval_requests, prompt_buffer = self._prepare_eval_requests(questions)
        
        if not eval_requests:
            logger.error("No valid evaluation requests prepared")
            return None
        
        # Save marked input data
        marked_input_file = os.path.join(self.eval_args.output_dir, "test_data_id.json")
        with open(marked_input_file, 'w') as f:
            json.dump(questions, f, indent=2)
        
        # Determine if we have image tasks
        has_images = any(req.task == "hpump" for req in eval_requests)
        
        # Format prompts for generation
        input_messages = self._format_prompts_for_generation(prompt_buffer, has_images)
        logger.info(f"Generating responses for {len(input_messages)} messages")
        
        # Generate responses
        outputs = self._generate_responses(input_messages)
        
        # Save results and prepare training data
        dpo_data, kto_data = self._save_results(outputs, eval_requests, answers_file)
        
        # Save DPO and KTO data
        dpo_file = os.path.join(self.eval_args.output_dir, f"dpo_train_{self.eval_args.answers_file}")
        with open(dpo_file, 'w') as f:
            json.dump(dpo_data, f, indent=2)
        
        kto_file = os.path.join(self.eval_args.output_dir, f"kto_train_{self.eval_args.answers_file}")
        with open(kto_file, 'w') as f:
            json.dump(kto_data, f, indent=2)
        
        # Compute metrics if requested
        if self.eval_args.compute_metrics:
            summary = compute_metrics(self.eval_args, cat_name, answers_file, questions)
        else:
            summary = None
        
        return summary


class MetricsCalculator:
    """Handles metrics calculation and visualization."""
    
    @staticmethod
    def extract_json_field(text: str, start_tag: str, field_name: str) -> Any:
        """Extract JSON field value after a specific tag."""
        start_idx = text.find(start_tag)
        if start_idx == -1:
            return None
        start_idx += len(start_tag)
        
        # Find end boundary
        end_idx = text.find("<|im_end|>", start_idx)
        if end_idx == -1:
            end_idx = len(text)
        
        # Extract and parse JSON
        json_str = text[start_idx:end_idx].strip().replace("'", '"')
        try:
            return json.loads(json_str)[field_name]
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Failed to extract field '{field_name}': {e}")
            return None
    
    @staticmethod
    def calculate_diff(response: Any, groundtruth: Any, task: str) -> Tuple[Optional[float], Any, Any]:
        """Calculate difference between response and groundtruth."""
        if task == "air_compressor":
            try:
                response_array = np.array(ast.literal_eval(str(response)))
                groundtruth_array = np.array(ast.literal_eval(str(groundtruth)))
                return np.mean(np.abs(response_array - groundtruth_array)), response_array, groundtruth_array
            except (ValueError, SyntaxError):
                return None, None, None
        else:
            if response is not None and groundtruth is not None:
                try:
                    return float(response) - float(groundtruth), response, groundtruth
                except (ValueError, TypeError):
                    return None, None, None
            return None, None, None
    
    @staticmethod
    def calculate_f1_score(tp: int, fp: int, fn: int) -> float:
        """Calculate F1 score from confusion matrix values."""
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        return f1_score
    
    @staticmethod
    def plot_confusion_matrix(tp: int, fp: int, fn: int, tn: int, output_dir: str, task_type: str):
        """Plot and save confusion matrix."""
        confusion_matrix = np.array([[tp, fp], [fn, tn]])
        class_labels = ['Anomaly', 'Normal']
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_labels, yticklabels=class_labels)
        
        plt.xlabel('Predicted Labels')
        plt.ylabel('True Labels')
        f1 = MetricsCalculator.calculate_f1_score(tp, fp, fn)
        plt.title(f'Confusion Matrix, F1: {f1:.2f}')
        
        figure_file = os.path.join(output_dir, f"{task_type}_confusion_matrix.png")
        plt.savefig(figure_file)
        plt.close()

        logger.info(f"F1 Score for {task_type} Anomaly Detection: {f1:.4f}")

    @staticmethod
    def plot_mse_histogram(mse_values: List[float], output_dir: str):
        """Plot and save MSE histogram."""
        plt.figure(figsize=(8, 6))
        plt.hist(mse_values, bins=5)
        plt.xlabel(f'Average Forecast MSE: {statistics.fmean(mse_values):.4f}')
        plt.ylabel('Frequency')
        plt.title('Histogram of Forecast MSE')
        
        figure_file = os.path.join(output_dir, "Forecast_MSE.png")
        plt.savefig(figure_file)
        plt.close()
        
        logger.info(f"Mean MSE: {statistics.fmean(mse_values):.4f}, "
                   f"Max: {max(mse_values):.4f}, Min: {min(mse_values):.4f}")


def get_substring_between(text: str, start_substring: str, end_substring: str) -> str:
    """Extract substring between two markers."""
    try:
        start_index = text.index(start_substring) + len(start_substring)
        end_index = text.index(end_substring, start_index)
        return text[start_index:end_index]
    except ValueError:
        logger.error(f"No start/end string found in text")
        return ""


def train_file_validation(file_name: str, data: List[Dict], output_dir: str, output_file_name: str):
    """Validate and split training files if they exceed size limit."""
    batch_file_number = math.ceil(os.path.getsize(file_name) / MAX_TRAIN_FILE_SIZE_bytes)
    
    if batch_file_number <= 1:
        return
    
    logger.info(f"File size {os.path.getsize(file_name) / (1024 * 1024):.0f}MB exceeds limit "
               f"{MAX_TRAIN_FILE_SIZE_bytes / (1024 * 1024):.0f}MB. Splitting into {batch_file_number} files.")
    
    chunk_size = len(data) // batch_file_number
    logger.info(f"Dataset length: {len(data)}, Chunk size: {chunk_size}")
    
    for i in range(batch_file_number):
        train_file_name = os.path.join(
            output_dir, 
            f"{output_file_name.split('.')[0]}_train_{i+1}.json"
        )
        
        start_idx = i * chunk_size
        end_idx = (i + 1) * chunk_size if i < batch_file_number - 1 else len(data)
        
        with open(train_file_name, 'wb') as train_file:
            train_file.write(orjson.dumps(data[start_idx:end_idx], option=orjson.OPT_INDENT_2))


class ResultsProcessor:
    """Processes evaluation results for different task types."""
    
    def __init__(self, metrics_calc: 'MetricsCalculator'):
        self.metrics_calc = metrics_calc
        self.reset_counters()
    
    def reset_counters(self):
        """Reset all metric counters."""
        self.fp = self.fn = self.tp = self.tn = 0
        self.eval_rsts = []
        self.eval_rsts_mse = []
        self.total_count = 0
    
    def process_sequence_task(self, item: Dict) -> bool:
        """Process sequence forecasting task and return success status."""
        response_string = get_substring_between(item['response'], "<WEA>", "</WEA>")
        groundtruth_string = get_substring_between(item['groundtruth'], "<WEA>", "</WEA>")
        
        try:
            response_array = np.array(ast.literal_eval(response_string))
            groundtruth_array = np.array(ast.literal_eval(groundtruth_string))
            mse = np.mean((response_array - groundtruth_array) ** 2)
            self.eval_rsts_mse.append(mse)
            return True
        except (ValueError, SyntaxError) as e:
            logger.warning(f"Failed to parse sequence data for item {item.get('id', 'unknown')}: {e}")
            return False
    
    def process_anomaly_task(self, item: Dict) -> bool:
        """Process anomaly detection task and return success status."""
        try:
            # Extract response and groundtruth
            response = self.metrics_calc.extract_json_field(item['response'], "</think>", 'anomaly')
            groundtruth = self.metrics_calc.extract_json_field(item['groundtruth'], "</think>\n", 'anomaly')
            
            # Calculate difference
            diff, resp_val, gt_val = self.metrics_calc.calculate_diff(response, groundtruth, item['task'])
            
            if diff is None:
                logger.warning(f"Could not calculate diff for item {item.get('id', 'unknown')}")
                return False
            
            # Update confusion matrix
            self._update_confusion_matrix(diff, resp_val, item['task'])
            
            # Store result
            self.eval_rsts.append({item['id']: abs(diff)})
            return True
            
        except Exception as e:
            logger.error(f"Error processing anomaly task for item {item.get('id', 'unknown')}: {e}")
            return False
    
    def _update_confusion_matrix(self, diff: float, resp_val: Any, task: str):
        """Update confusion matrix counters based on difference."""
        if abs(diff) > 0.2:
            # Significant difference - classification error
            if diff > 0.2:
                self.fp += 1  # False positive
            elif diff < -0.2:
                self.fn += 1  # False negative
        else:
            # Small difference - correct classification
            if task == "air_compressor":
                is_anomaly = np.mean(resp_val) > 0.5
            else:
                is_anomaly = resp_val > 0.5
            
            if is_anomaly:
                self.tp += 1  # True positive
            else:
                self.tn += 1  # True negative
    
    def get_negative_ids(self, threshold: float = 0.2) -> List[int]:
        """Extract IDs of samples with significant errors."""
        negative_ids = []
        for eval_rst in self.eval_rsts:
            for item_id, error_value in eval_rst.items():
                if error_value > threshold and item_id not in negative_ids:
                    negative_ids.append(int(item_id))
        return negative_ids
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of all computed metrics."""
        return {
            'total_count': self.total_count,
            'confusion_matrix': {
                'tp': self.tp,
                'tn': self.tn,
                'fp': self.fp,
                'fn': self.fn
            },
            'f1_score': self.metrics_calc.calculate_f1_score(self.tp, self.fp, self.fn) if self.eval_rsts else 0,
            'num_sequence_results': len(self.eval_rsts_mse),
            'num_anomaly_results': len(self.eval_rsts)
        }


def compute_metrics(args, cat_name: str, answers_file: str, questions: List[Dict]) -> Dict:
    """Compute evaluation metrics from results."""
    logger.info(f"Computing metrics for {cat_name}")
    
    # Load results
    results_data = orjsonl.load(answers_file)
    logger.info(f"Loaded {len(results_data)} results")
    
    # Initialize processors
    metrics_calc = MetricsCalculator()
    results_processor = ResultsProcessor(metrics_calc)
    
    # Process each result item
    for item in results_data:
        task_type = item.get('task', 'unknown')
        
        if task_type == "sequence":
            success = results_processor.process_sequence_task(item)
        else:
            success = results_processor.process_anomaly_task(item)
        
        if success:
            results_processor.total_count += 1
    
    # Generate visualizations
    _generate_visualizations(results_processor, metrics_calc, args.output_dir, task_type)
    
    # Save negative examples for retraining
    negative_ids = results_processor.get_negative_ids(threshold=0.2)
    _save_negative_examples(negative_ids, questions, args.output_dir)
    
    # Log summary
    summary = results_processor.get_metrics_summary()
    logger.info(f"Metrics summary: {summary}")
    
    return summary


def _generate_visualizations(results_processor: ResultsProcessor, 
                             metrics_calc: MetricsCalculator, 
                             output_dir: str,
                             task_type: str):
    """Generate all visualization plots."""
    # Plot MSE histogram for sequence tasks
    if results_processor.eval_rsts_mse:
        metrics_calc.plot_mse_histogram(results_processor.eval_rsts_mse, output_dir)
        logger.info(f"Generated MSE histogram with {len(results_processor.eval_rsts_mse)} samples")
    
    # Plot confusion matrix for anomaly tasks
    if results_processor.eval_rsts:
        metrics_calc.plot_confusion_matrix(
            results_processor.tp, 
            results_processor.fp, 
            results_processor.fn, 
            results_processor.tn, 
            output_dir,
            task_type
        )
        logger.info(f"Generated confusion matrix with {len(results_processor.eval_rsts)} samples")


def _save_negative_examples(negative_ids: List[int], 
                            questions: List[Dict], 
                            output_dir: str):
    """Filter and save negative examples for retraining."""
    if not negative_ids:
        logger.info("No negative examples found")
        return
    
    filtered_sft = [item for item in questions if item.get("id") in negative_ids]
    
    logger.info(f"Found {len(filtered_sft)} negative examples out of {len(negative_ids)} IDs")
    
    if filtered_sft:
        filtered_sft_file = os.path.join(output_dir, "negative_sft.json")
        with open(filtered_sft_file, 'w') as f:
            json.dump(filtered_sft, f, indent=2)
        
        # Validate and split if needed
        train_file_validation(filtered_sft_file, filtered_sft, output_dir, "negative_sft.json")
        logger.info(f"Saved negative examples to {filtered_sft_file}")

def run_eval() -> None:
    """Entry point for running evaluation."""
    evaluator = Evaluator()
    result = evaluator.eval()
    if result:
        print(f"Evaluation completed: {result}")
    else:
        print("Evaluation completed successfully")
