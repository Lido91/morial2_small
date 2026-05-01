import yaml
import numpy as np

def read_yaml(file_path):
    with open(file_path, 'r') as file:
        # Load the YAML content
        data = yaml.safe_load(file)
    return data

if __name__ == "__main__":
    config = read_yaml('config.yaml')
    print(config['weights'])
