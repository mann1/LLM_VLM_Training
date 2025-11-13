import os
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient, Input, Output, command
from azure.ai.ml.constants import AssetTypes, InputOutputModes
from azure.ai.ml.entities import AmlCompute, ResourceConfiguration
from azure.ai.ml import MpiDistribution

class aml_cluster():
    def __init__(self, workspace_name: str, 
                 resource_group: str, 
                 subscription_id: str, 
                 compute_target: str, 
                 input_data_path: str,
                 input_model_path: str,
                 output_model_path: str, 
                 env_variables: dict, 
                 number_of_nodes: int):
        self.workspace_name = workspace_name
        self.resource_group = resource_group
        self.subscription_id = subscription_id
        self.env_variables = env_variables
        self.number_of_nodes = number_of_nodes
        self.compute_target = compute_target
        data_type = AssetTypes.URI_FOLDER # (data is linked as a folder)
        model_type = AssetTypes.CUSTOM_MODEL # (this defines a custome ML model)
        input_mode = InputOutputModes.RO_MOUNT #  (read-only mount)
        output_mode = InputOutputModes.RW_MOUNT
        self.inputs = dict(
            input_data=Input(path=input_data_path, type=data_type, mode=input_mode),
            input_model=Input(path=input_model_path, type=data_type, mode=input_mode)
        )
        self.outputs = dict(
            output_data=Output(
                path=output_model_path, type=model_type, mode=output_mode
            ),
        )
        try:
            self.ml_client = MLClient(DefaultAzureCredential(), subscription_id, resource_group, workspace)
        except Exception as e:
            print("Error connecting to Azure ML workspace: ", e)
        self.get_compute_target(compute_target)

    def get_compute_target(self, compute_target):
        try:
            self.ml_client.compute.get(compute_target)
        except Exception:
            print("Creating a new gpu compute target...")
            compute = AmlCompute(
                name=compute_target, size="Standard_NC96ads_A100_v4", min_instances=1, max_instances=4
            )
            self.ml_client.compute.begin_create_or_update(compute).result()

    def start_aml_cluster(self, experiment_name: str, display_name: str, code_dir: str, command_str: str, environment_docker_name: str, shared_memory_size: str):
        if self.number_of_nodes > 1:
            number_of_processes_per_node = 8  # Number of processes to use per node for distributed training. The max number depends on the number of GPUs per node
            command_job = command(
                experiment_name=experiment_name,
                display_name=display_name,
                code = code_dir, #This can be a local dir or a Azure Blob, 
                command=command_str,
                inputs=self.inputs,
                outputs=self.outputs,
                environment=environment_docker_name, #This is the name of the environment you created. Can be found under the Environments tab in the Azure Machine Learning Studio
                environment_variables=self.env_variables,
                compute=self.compute_target, #This is the name of the compute target you created. Can be found under the Compute tab in the Azure Machine Learning Studio
                shm_size=shared_memory_size,  #This is the shared memory size. If you are using a large model, you may need to increase this value
                instance_count=self.number_of_nodes,
                distribution={"type": "PyTorch"}
            )
        else:
            command_job = command(
                experiment_name=experiment_name,
                display_name=display_name,
                code = code_dir, #This can be a local dir or a Azure Blob, 
                command=command_str,
                inputs=self.inputs,
                outputs=self.outputs,
                environment=environment_docker_name, #This is the name of the environment you created. Can be found under the Environments tab in the Azure Machine Learning Studio
                environment_variables=self.env_variables,
                compute=self.compute_target, #This is the name of the compute target you created. Can be found under the Compute tab in the Azure Machine Learning Studio
                shm_size=shared_memory_size,  #This is the shared memory size. If you are using a large model, you may need to increase this value
                instance_count=self.number_of_nodes,
            )
        command_job.resources = ResourceConfiguration(
            instance_type="Standard_NC96ads_A100_v4" , instance_count=self.number_of_nodes
        ) 
        returned_job = self.ml_client.jobs.create_or_update(command_job)
        # get a URL for the status of the job
        return returned_job.studio_url

if __name__ == "__main__":

    

    subscription_id = '4ad9bb3c-c868-41c2-8c11-e202f5d87b59'
    resource_group = 'shalex-t170-20250924'
    workspace = 'shalex-dev-cvx'
    compute_target = "ND-A100"
    env_variables = {
        "DISABLE_MLFLOW_INTEGRATION": True,
        "DISABLE_VERSION_CHECK": True,
        "NCCL_DEBUG": "OFF",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "600",
        "TORCH_KERNEL_CACHE_PATH": "/tmp",
        "NCCL_LAUNCH_MODE": "PARALLEL",  # Use parallel launch mode
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",  # Avoid record streams for better performance
        }
    number_of_nodes = 8

    azure_root = f"azureml://subscriptions/{subscription_id}/resourcegroups/{resource_group}/workspaces/{workspace}/datastores/workspaceblobstore/paths/"
    input_data_path = azure_root + "local-prototyping/data/nama1/sft_rl_2_2"
    input_model_path = azure_root + "local-prototyping/orig_models/Qwen-Qwen3-VL-30B-A3B-Instruct"
    output_model_path = azure_root + "local-prototyping/ft_models/qwen3vl_30B_sft_2_2_improved_loss_ep5_bz128_lr2_5e-5-instruct"

    st_cmd = f"pip install --no-deps -e . && FORCE_TORCHRUN=1 NNODES={number_of_nodes} llamafactory-cli train examples/train_full/qwen3vl_full_sft.yaml ${{inputs.input_data}} ${{inputs.input_model}} ${{outputs.output_data}}"

    my_cluster = aml_cluster(workspace, resource_group, subscription_id, compute_target, input_data_path, input_model_path, output_model_path, env_variables, number_of_nodes)
    job_url = my_cluster.start_aml_cluster(experiment_name="qwen3vl_30B_sft_2_2", 
                                 display_name="qwen3vl_30B_sft_2_2_improved_loss_ep5_bz128_lr2_5e-5-instruct",
                                 code_dir="../LLaMA-Factory", 
                                 command_str=st_cmd,
                                 environment_docker_name="SFT_training:6",
                                 shared_memory_size="256g")
    print("Job URL: ", job_url)
