from timesfm_trainer import *
from sklearn.model_selection import train_test_split

def single_test(config, participant_id, num_participant):

    test_data_path = config['dataset_path'] + f'{participant_id}_data.npy'
    test_label_path = config['dataset_path'] + f'{participant_id}_label.npy'

    test_data = np.load(test_data_path)
    test_label = np.load(test_label_path)

    data_shape = list(test_data.shape)
    data_shape[0] = 0
    data_shape = tuple(data_shape)

    data_all = np.empty(data_shape)
    label_all = np.empty((0))

    for i in range(num_participant):
        if i != participant_id:
            data_user = np.load(config['dataset_path'] + f'{i}_data.npy')
            label_user = np.load(config['dataset_path'] + f'{i}_label.npy')
            data_all = np.concatenate((data_all, data_user))
            label_all = np.concatenate((label_all, label_user))

    X_train, X_val, y_train, y_val = train_test_split(data_all, label_all, test_size=0.2, random_state=42)

    np.save(config['dataset_path'] + 'X_train.npy', X_train)
    np.save(config['dataset_path'] + 'y_train.npy', y_train)
    np.save(config['dataset_path'] + 'X_val.npy', X_val)
    np.save(config['dataset_path'] + 'y_val.npy', y_val)
    np.save(config['dataset_path'] + 'X_test.npy', test_data)
    np.save(config['dataset_path'] + 'y_test.npy', test_label)

    trainer = CustomTrainer(config)
    trainer.train()

    return trainer.best_test


if __name__ == "__main__":
    # Load Config
    parser = argparse.ArgumentParser(description="Finetune a MOMENT model.")
    parser.add_argument('--config_path', required=True, help="Path to the config yaml file.")
    arguments = parser.parse_args()
    config_path = arguments.config_path
    config = read_yaml(config_path)  

    final_result = []

    #MAUS: 22

    num_participant = 22

    for i in range(num_participant):
        result = single_test(config, i, num_participant)
        final_result.append(result)
        torch.cuda.empty_cache()

    final_result = np.array(final_result)
    print(final_result)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    np.save(config['output_dir'] + 'result_leave_one_out_' + timestamp, final_result)

    config_path = config['output_dir'] + 'result_leave_one_out_' + timestamp + '_config.yaml'
    with open(config_path, 'w') as config_file:
        yaml.dump(config, config_file, default_flow_style=False)
