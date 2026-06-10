import os
import torch
import pandas as pd
from manet_secure_routing.src.utils.seed import set_seed
from manet_secure_routing.src.utils.logger import setup_logger
from manet_secure_routing.src.utils.visualization import plot_ids_comparison
from manet_secure_routing.src.training.train_md_lstm import load_config, preprocess_dataset, train_pytorch_model
from manet_secure_routing.src.training.evaluate_md_lstm import evaluate_pytorch_model, evaluate_svm_baseline
from manet_secure_routing.src.models.md_lstm import MDLSTM
from manet_secure_routing.src.models.baselines import BaselineDNN, BaselineLSTM

def run_experiment():
    set_seed(42)
    logger = setup_logger("Exp_Dataset1")
    
    # Paths
    base_dir = "/Users/Siddhesh/My-Files/MANET/manet_secure_routing"
    config_path = os.path.join(base_dir, "config/md_lstm.yaml")
    data_path = os.path.join(base_dir, "datasets/raw/cicids2017/cicids2017.csv")
    results_dir = os.path.join(base_dir, "results")
    
    config = load_config(config_path)
    model_cfg = config['model']
    
    logger.info("Preprocessing CICIDS2017 dataset...")
    X_train, y_train, X_test, y_test, num_features = preprocess_dataset(
        dataset_name='cicids2017', 
        filepath=data_path, 
        test_split=0.2
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # 1. Train Proposed MD-LSTM
    logger.info("Training proposed MD-LSTM model...")
    md_lstm_model = MDLSTM(
        feature_dim=num_features,
        hidden_dim=model_cfg['hidden_dim'],
        conv_out_channels=model_cfg['conv_out_channels'],
        dilation=model_cfg['dilation'],
        dropout_prob=model_cfg['dropout']
    )
    md_lstm_model = train_pytorch_model(
        model=md_lstm_model,
        X_train=X_train, y_train=y_train,
        X_val=X_test, y_val=y_test,
        epochs=model_cfg['epochs'],
        batch_size=model_cfg['batch_size'],
        lr=model_cfg['learning_rate'],
        device=device
    )
    md_lstm_metrics, _ = evaluate_pytorch_model(md_lstm_model, X_test, y_test, device)
    
    # Save model checkpoint
    model_save_path = os.path.join(results_dir, "models/md_lstm_cicids2017.pth")
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save(md_lstm_model.state_dict(), model_save_path)
    logger.info(f"Saved MD-LSTM model to: {model_save_path}")
    
    # 2. Train Baseline LSTM
    logger.info("Training standard LSTM baseline...")
    base_lstm = BaselineLSTM(feature_dim=num_features, hidden_dim=model_cfg['hidden_dim'])
    base_lstm = train_pytorch_model(
        model=base_lstm,
        X_train=X_train, y_train=y_train,
        X_val=X_test, y_val=y_test,
        epochs=model_cfg['epochs'],
        batch_size=model_cfg['batch_size'],
        lr=model_cfg['learning_rate'],
        device=device
    )
    lstm_metrics, _ = evaluate_pytorch_model(base_lstm, X_test, y_test, device)
    
    # 3. Train Baseline DNN
    logger.info("Training standard DNN (MLP) baseline...")
    base_dnn = BaselineDNN(feature_dim=num_features, hidden_dim=model_cfg['hidden_dim'])
    base_dnn = train_pytorch_model(
        model=base_dnn,
        X_train=X_train, y_train=y_train,
        X_val=X_test, y_val=y_test,
        epochs=model_cfg['epochs'],
        batch_size=model_cfg['batch_size'],
        lr=model_cfg['learning_rate'],
        device=device
    )
    dnn_metrics, _ = evaluate_pytorch_model(base_dnn, X_test, y_test, device)
    
    # 4. Train SVM Baseline
    logger.info("Training SVM baseline...")
    svm_metrics, _ = evaluate_svm_baseline(X_train, y_train, X_test, y_test)
    
    # 5. Compare & Save
    metrics_summary = {
        'SVM': svm_metrics,
        'DNN': dnn_metrics,
        'LSTM': lstm_metrics,
        'MD-LSTM (Proposed)': md_lstm_metrics
    }
    
    # Print results table
    df_metrics = pd.DataFrame(metrics_summary).T
    logger.info("\n--- Performance Metrics Comparison (CICIDS2017) ---\n" + df_metrics.to_string())
    
    # Save table
    table_save_path = os.path.join(results_dir, "tables/metrics_cicids2017.csv")
    os.makedirs(os.path.dirname(table_save_path), exist_ok=True)
    df_metrics.to_csv(table_save_path)
    
    # Plot comparison
    plot_save_path = os.path.join(results_dir, "figures/metrics_cicids2017.png")
    plot_ids_comparison(metrics_summary, plot_save_path)

if __name__ == "__main__":
    run_experiment()
