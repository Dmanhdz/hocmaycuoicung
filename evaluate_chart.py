import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Import custom modules
try:
    from src.models import FaceAnalysisModels
    from src.data_loader import UTKFaceGenerator
except ImportError:
    # Fallback for direct script execution
    from models import FaceAnalysisModels
    from data_loader import UTKFaceGenerator

def load_and_evaluate_model(model_path, data_dir, img_size=(224, 224), flat_sequence=False):
    """
    Load and evaluate a single model
    
    Args:
        model_path: Path to the model file
        data_dir: Directory containing UTKFace dataset
        img_size: Input image size
        flat_sequence: Whether to use flat sequence (for MLP)
        
    Returns:
        Dictionary containing evaluation metrics
    """
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}")
        return None
    
    print(f"\nEvaluating {os.path.basename(model_path)}...")
    
    # Load model with custom objects
    model = load_model(
        model_path,
        custom_objects={'f1_score': FaceAnalysisModels.f1_score}
    )
    
    # Initialize data generator
    val_gen = UTKFaceGenerator(
        data_dir=data_dir,
        batch_size=32,
        img_size=img_size,
        sequence_length=10,
        flat_sequence=flat_sequence,
        validation=True
    )
    
    # Evaluate model
    results = model.evaluate(val_gen.generate(), steps=len(val_gen), return_dict=True, verbose=1)
    
    # Extract relevant metrics
    metrics = {
        'precision': results.get('gender_output_precision', 0),
        'recall': results.get('gender_output_recall', 0),
        'f1_score': results.get('gender_output_f1_score', 0)
    }
    
    return metrics

def plot_comparison(results):
    """Generate and save comparison chart"""
    if not results:
        print("No valid results to plot")
        return
    
    models = list(results.keys())
    metrics = ['precision', 'recall', 'f1_score']
    num_models = len(models)
    num_metrics = len(metrics)
    
    # Set up the plot
    plt.figure(figsize=(12, 6))
    bar_width = 0.25
    index = np.arange(num_models)
    colors = ['#4c72b0', '#55a868', '#c44e52']
    
    # Create bars for each metric
    for i, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        bars = plt.bar(
            index + i * bar_width,
            values,
            bar_width,
            label=metric.capitalize(),
            color=colors[i]
        )
        
        # Add value labels on top of bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width()/2.,
                height + 0.01,
                f'{value:.3f}',
                ha='center',
                va='bottom'
            )
    
    # Customize the plot
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison (Gender Classification)')
    plt.xticks(index + bar_width, models, rotation=0)
    plt.ylim(0, 1.1)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig('comparison_chart.png', dpi=300, bbox_inches='tight')
    print("\nComparison chart saved as 'comparison_chart.png'")
    plt.close()

def main():
    # Configuration
    data_dir = 'data/UTKFace'
    model_paths = {
        'MLP': 'models/mlp_best_model.h5',
        'LSTM': 'models/lstm_best_model.h5',
        'GRU': 'models/gru_best_model.h5'
    }
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found at {data_dir}")
        return
    
    # Evaluate each model
    results = {}
    for model_name, model_path in model_paths.items():
        flat_sequence = (model_name == 'MLP')
        metrics = load_and_evaluate_model(
            model_path=model_path,
            data_dir=data_dir,
            flat_sequence=flat_sequence
        )
        if metrics:
            results[model_name] = metrics
    
    # Generate comparison chart
    if results:
        plot_comparison(results)
    else:
        print("No valid models were evaluated.")

if __name__ == "__main__":
    main()
