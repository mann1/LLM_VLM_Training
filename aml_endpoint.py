import os
import logging
import json
import numpy
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from typing import Any, Dict, List, Optional, Tuple

pump_decision_rules = """You are tasked to do centrifugal pump anomaly analysis based on the pump's current operating condition and an image contains a Pareto Curve for the H centrifugal pump. Here is the guideline on how to interpret the image:
1) The Y axis represents the Total Dynamic Head, the X axis represents the Flowrate. 
2) The area between the red curve (labeled as Lower Bound) and the blue curve (labeled as Uppper Bound) represents the optimal operating condition of a centrifugal pump. 
3) Inside the area between the red curve and blue curve, the points closer to the green curve, the more optimal the pump is.
4) The area below the red curve or above the blue curve represents the pump is at anomaly operating condition. For any point in that area, the further it belows the red curve or above the blue curve, the more serious the issue the pump has. If a point is not far below or close to the red curve, then the pump is functionally sound but is experiencing performance issues, needs more frequent monitoring.
5) The area between the purple dash line (lower bound of the setpoint) and orange dash lines (upper bound of the setpoint) is the acceptable region of the flow rate. Therefore, if a pump is working at the optimal operating condition, it has to be in the area between the red and blue curve PLUS in the area between the purle and orange dask lines.


A black dot on the image represents the current condition of the pump. If the black dot meets any one of the conditions below, then the pump is at anomaly operating condition and needs immediate attention:
    - 1) The black dot is in the area below the red lower bound curve or above the blue upper bound curve.
    - 2) The black dot is in the area to the right of the upper bound of the setpoint (orange dash line).
    - 3) The flow rate is < 1850 or > 6500 (Operating out of the design flow rate range → higher risk of mechanical issues).
    NOTE: If the black dot is in the area to the left of the black dash line, then the pump is shutdown, NOT an anomaly, no action needed.

If a pump meets any one of the condition below, then the pump is at sub-optimal operating condition and needs more monitoring:
    - pump choke percentage is > 85 (Higher choke percentage → lower efficiency → higher risk of mechanical issues).

If a pump meets the condtions below, then the pump is at the optimal operating condition no action needed
    - The black dot is in the area between the red and blue curve and between the purple dash line (lower bound of the setpoint) and orange dash lines (upper bound of the setpoint) 

If the black dot is in the area to the left of the black dash line, then the pump is shutdown. Therefore, regardless whether it is below red lower bound curve or above blue upper bound curve, it is NOT an anomaly, no action needed.

You will be provided with visual hints to help you better understand the pump's current operating condition. If there is a conflict between the visual hint and your visual analysis, ignore your analysis and use the hint to make anomaly decisions.
Your ouput MUST include a reasoning process at the beginning, then follow up by your verdict of the pump's status. Here are the instructions for each of them:
a. Your reasoning processing should contain the following steps, with each step as detailed as possible:
    - Visual analysis to compare the point's location to the red, green, blue curves. (dont read the value of flowrate and total dynamic head) to determine pump's status based on the instruction above.
    - Using results from last step to compare against all the conditions.
    - Conclusion.
    - The steps above should be included in <think> </think>
b. You should determine the pump status first, then assign a score based on verdict. The final output should be a JSON format between 0 and 1: {"anomaly": <your verdict score>, "conclusion": "<your detailed conclusion from the last step of reasoning>"}.
    - 0.0 means the pump is operating at optimal condition condition or the pump is shutdown, no action needed.
    - 0.5 means the pump is operating at sub-optimal condition condition.
    - 1.0 means the anomaly condition needs immediate action.
c. Dont mention your were given the hints in your reasoning and output. Your Output should only contain the reasoning process and the final verdict in JSON format in plain text.
Follow the above instructions strictly and step by step.
"""

pump_system_prompt = """You are an assistant for the oil/gas industry. To provide useful information to the users, you must engage in a rigorous, multi-stage reasoning routine before delivering clear and accurate answers. This routine involves a full cycle that includes analysis, summarization steps, and iterative refinement to establish a well-founded line of thought.
Organize every response into two primary parts, using the exact format shown below:
<think> {Thought section} </think> {Solution section}
1. Thought section:
    - Lay out your reasoning step by step.
    - For each step, cover activities such as dissecting the question, in-depth analysis, summarizing key points steps as needed.
2. Solution section:
    - After the explorations described in the Thought section, present the answer you judge to be correct.
    - Ensure this final answer is logical, accurate, your final output should be a JSON format as instructed by the user.
"""

acp_system_prompt = """You are an assistant for doing air compressor anomaly detection. The air compressor system is critical for production efficiency and safety; therefore, You must provide a rigorous reasoning routine before delivering accurate answers.
Your reasponse should include two sections, using the exact format shown below:
<think> {Thought section} </think> {Solution section}
1. Thought section:
    - Calculate and provide insights based on the input data sequence.
2. Solution section:
    - Provide an accurate answer based on reasoning in the Thought section
    - Format your answer as a JSON format as instructed by the user.
"""

def init():
    """
    This function is called when the container is initialized/started, typically after create/update of the deployment.
    You can write the logic here to perform init operations like caching the model in memory
    """
    global model, sampling_params, tokenizer, message_processor
    # AZUREML_MODEL_DIR is an environment variable created during deployment.
    # It is the path to the model folder (./azureml-models/$MODEL_NAME/$VERSION)
    # Please provide your model's folder name if there is one
    model_path =  os.getenv("AZUREML_MODEL_DIR")
    logging.info(f"Model path: {model_path}")
    from vllm import LLM, SamplingParams
    num_gpus = torch.cuda.device_count()
    logging.info(f"Detected {num_gpus} GPUs for vLLM tensor parallelism")
    
    model = LLM(
        model=model_path,
        tokenizer=model_path,
        gpu_memory_utilization=0.85,
        tensor_parallel_size=1,
        trust_remote_code=True,
        enable_chunked_prefill=True,
        max_model_len=12000,
        limit_mm_per_prompt={"video": 0},
        enable_expert_parallel=True,
        dtype="bfloat16"  # Enable Flash Attention 2 with bfloat16 for H100/A100 GPUs
    )
    
    sampling_params = SamplingParams(
        temperature=0.4,
        seed=42,
        max_tokens=7000,
        skip_special_tokens=False
    )
    tokenizer = model.get_tokenizer()
    processor = AutoProcessor.from_pretrained(model_path, cache_dir="/tmp/cache")
    message_processor = MessageProcessor(processor=processor, data_dir="/tmp/data")
    logging.info("Init complete")


def run(raw_data):
    """
    This function is called for every invocation of the endpoint to perform the actual scoring/prediction.
    In the example we extract the data from the json input and call the scikit-learn model's predict()
    method and return the result back
    """
    """
    {"task": "hpump",
     "input": {
        "flowrate": flow_rate,
        "tdh": tdh,
        "choke": choke,
        "setpoint": setpoint
        }
    }
    {"task": "air_compressor",
     "input": [136.82, 136.85, 136.91, 136.97, 137.03, 137.09, 137.15, 137.5, 137.92]
    }
    """


    logging.info("model 1: request received")
    data = json.loads(raw_data)
    if data.get("task") == "hpump":
        user_prompt = f"The pump is currently operating at the point marked by a black dot on the chart. The choke position is {data["input"]["choke"]} %. The present flow rate is {data["input"]["flowrate"]}. The flow-rate set-point is permitted to vary between a lower limit of {data["input"]["setpoint"]-100} and an upper limit of {data["input"]["setpoint"]+100}."

    

    prompt_buffer = message_processor._prepare_eval_requests(questions)
    
    has_images = any(req.task == "hpump" for req in eval_requests)
        
    # Format prompts for generation
    input_messages = message_processor._format_prompts_for_generation(prompt_buffer, has_images)

    outputs = model.generate(input_messages, sampling_params)
    logging.info("Request processed")
    return outputs.tolist()

def generate_image(flowrate:float, tdh:float, uid:str, setpoint:float, save_dir:str) -> str:
    plt.figure(figsize=(10, 8))
    # Plot each curve
    flowrate_hi = [0.0, 351.6447449, 603.2894897, 851.4391479, 1103.083862,
 1351.233521, 1602.878296, 1781.126587, 2099.177734, 2350.822266,
 2598.971924, 2850.616699, 3098.766357, 3598.560791, 4101.850098,
 4601.644531, 5108.429199, 5604.728516, 6104.522949, 6604.317383,
 7104.111816, 7540.995117]
    tdh_hi = [3382.351318, 3409.687744, 3409.571777, 3389.849365, 3362.282227, 3326.873779,
 3283.620361, 3252.165527, 3193.195313, 3153.863525, 3110.611816, 3071.280029,
 3031.949707, 2972.895752, 2909.918457, 2846.942627, 2760.434326, 2654.322998,
 2501.151367, 2312.685547, 2061.474487, 1798.527832]
    flowrate_ = [0.0, 251.6447296, 503.2894592, 751.4391479, 1003.083862,
 1251.233521, 1502.878296, 1681.126587, 1999.177612, 2250.822266,
 2498.971924, 2750.616699, 2998.766357, 3498.560791, 4001.850342,
 4501.644531, 5008.429199, 5504.728516, 6004.522949, 6504.317383,
 7004.111816, 7440.995117]
    tdh_ = [3282.351318, 3309.687744, 3309.571777, 3289.849365, 3262.282227, 3226.873779,
 3183.620361, 3152.165527, 3093.195313, 3053.863525, 3010.611816, 2971.280029,
 2931.949707, 2872.895752, 2809.918457, 2746.942627, 2660.434326, 2554.322998,
 2401.151367, 2212.685547, 1961.474487, 1698.527832]
    flowrate_low = [0.0, 151.6447296, 403.2894592, 651.4391479, 903.0838623,
 1151.233521, 1402.878296, 1581.126587, 1899.177612, 2150.822266,
 2398.971924, 2650.616699, 2898.766357, 3398.560791, 3901.850342,
 4401.644531, 4908.429199, 5404.728516, 5904.522949, 6404.317383,
 6904.111816, 7340.995117]
    tdh_low = [2982.351318, 3009.687744, 3009.571777, 2989.849365, 2962.282227, 2926.873779,
 2883.620361, 2852.165527, 2793.195313, 2753.863525, 2710.611816, 2671.280029,
 2631.949707, 2572.895752, 2509.918457, 2446.942627, 2360.434326, 2254.322998,
 2101.151367, 1912.685547, 1661.474487, 1398.527832]
    
    plt.plot(flowrate_hi, tdh_hi, label='Upper Bound', color='blue')
    plt.plot(flowrate_, tdh_,  label='Average', color='green')
    plt.plot(flowrate_low, tdh_low, label='Lower Bound', color='red')
    plt.plot([flowrate], [tdh], marker='o', markersize=12, color='black')
    plt.axvline(x=setpoint-100, color='purple', linestyle='--', label=f'setpoint Lower Bound')
    plt.axvline(x=setpoint+100, color='orange', linestyle='--', label=f'setpoint Upper Bound')
    if setpoint < 1000:
        stop = setpoint-150
    else:
        stop = 1000
    plt.axvline(x=stop, color='black', linestyle='--', label=f'stop region')

    # Add labels, title, and legend
    plt.xlabel('X Flowrate. Unit: bbl/d')
    plt.ylabel('Y Total Dynamic Head. Unit: psi')
    plt.title('Pareto Curves for H Centrifugal Pump')
    plt.legend()

    # Add grid and show the plot
    plt.grid(True)
    image_file = f'{save_dir}/{uid}.png'
    plt.savefig(image_file, format='png', dpi=300)  # dpi=300 for high resolution
    return image_file

@dataclass
class EvalRequest:
    """Data class for evaluation request."""
    request_id: int
    task: str
    messages: List[Dict]
    prompt_data: Any


class MessageProcessor:
    """Handles message processing for different tasks."""
    
    def __init__(self, processor: AutoProcessor, data_dir: str):
        self.processor = processor
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
    
    def process_image_task(self, line: Dict, request_id: int) -> Tuple[Any, Dict]:
        """Process tasks that require images (e.g., hpump)."""
        image_path = line.get("images", [None])[0]
        if not image_path:
            logging.warning(f"No image path found for pump task at request_id {request_id}")
            raise ValueError("Missing image path for pump task")
        
        # Handle relative or absolute paths
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.data_dir, image_path)
        
        if not os.path.exists(image_path):
            logging.error(f"Image not found: {image_path}")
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
        )
    
    def _prepare_eval_requests(self, questions: List[Dict]) -> Tuple[List[EvalRequest], List[Any]]:
        """Prepare all evaluation requests from questions."""
        prompt_buffer = []
        
        for request_id, line in enumerate(tqdm(questions, desc="Preparing requests")):
            line["id"] = request_id
            
            try:
                eval_req = self.prepare_eval_request(line, request_id)
                prompt_buffer.append(eval_req.prompt_data)
            except (ValueError, FileNotFoundError) as e:
                logging.error(f"Failed to process request {request_id}: {e}")
                continue
        return prompt_buffer
    
    def _format_prompts_for_generation(self, prompt_buffer: List[Any], has_images: bool) -> List[Any]:
        """Format prompts based on whether they contain images."""
        if not has_images:
            # Text-only: apply chat template
            return tokenizer.apply_chat_template(
                prompt_buffer, 
                tokenize=False, 
                add_generation_prompt=True
            )
        else:
            # Image tasks: use pre-formatted prompts
            return prompt_buffer