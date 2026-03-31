# Face Alignmet Task

## Set up

First of all please download dataset from the source in the root directory: https://drive.google.com/drive/folders/14SuquUfcZpY8uVTnqbasXqMd--cR8Ybv

After that you need to create enviromnet and install all the packages

```
conda create -n vision_labs python=3.13.1
conda activate tddpm

pip install -r requirements.txt
```

of if you are using only python3.13.1

```
python3 -m venv vision_labs
source vision_labs/bin/activate

pip install -r requirements.txt
```
## Training models

If you will train model first time it will download dataset about 5-6 minutes for each of dataset. after that everythong will be downloaded in less then 5 seconds.

```
python train_model.py --model <name_model> --train_data <variant_of_train_data> --val_data <variant_of_val_data> --batch_size <any normal number> --loss <type of the loss>
```

There are the variants:
1. <name_model> - any of the ```mobilenet, resnet, multi_head_resnet```
2. <variant_of_train_data> - you can three training datasets varinta only 300W and then ypu need to write the ```300w```, Menpo - ```menpo```, or combination of two datasets - ```both```
3. <variant_of_val_data>  - ```300w``` or ```menpo```
4. <loss> - ```l1``` or ```weighted_l1```

Example

```
python train_model.py --model resnet --train_data both --val_data menpo --batch_size 64 --loss l1
```

After training all the weights will be saved to the ```<name_model>_models_<variant_of_train_data>``` directory.

## Evaluation 

To build graphs and compute the metrics you need to run the following:

```
python evaluate.py --model <name_model> --train_data <variant_of_train_data> 
```

Example 

```
python evaluate.py --model resnet --train_data both 
```

## Build images with Grond Truth and predicting points

You can also build the images with predicting point with following command:

```
python check_validation.py --model <name_model> --train_data <variant_of_train_data>
```

Example

```
python check_validation.py --model multi_head_resnet --train_data both
```

## Already trained models
You can evaluate and build graphs also exicting and already trained models, just select any desired model from the ```mobilenet, resnet, multi_head_resnet``` and run last two commands.