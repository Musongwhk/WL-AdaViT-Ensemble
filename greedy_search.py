import os
import sys
import re
import json
import numpy as np

from utils.utils import Utility

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(root_dir)

# ====================== Configuration ======================
USE_PUBLIC_DATASET = True
PUBLIC_DATA_DIR = '/data/NAS/FAIR'
root_dir = os.getcwd()
if not USE_PUBLIC_DATASET:
    DATA_DIR = os.path.join(root_dir, 'input_data/')
else:
    DATA_DIR = PUBLIC_DATA_DIR

OUTPUT_DIR = "./experiment_outputs/greedy_search_results/"

ROOT_DIRS = [
    "./experiment_outputs/",
]

VAL_SCORE_PATTERN = re.compile(r"Val averaged score:\s*([-\d\.eE]+)")

# ====================== Scoring Functions ======================
class Score:
    @staticmethod
    def _score_phase_tmp(true_cosmo, infer_cosmo, errorbar):
        sq_error = (true_cosmo - infer_cosmo) ** 2
        scale_factor = 1000
        score = - np.sum(sq_error / errorbar ** 2 + np.log(errorbar ** 2) + scale_factor * sq_error, 1)
        return score

def relative_l2_error_np(pred, target, eps=1e-8):
    diff_norm = np.linalg.norm(pred - target, axis=1)
    target_norm = np.linalg.norm(target, axis=1)
    return float((diff_norm / (target_norm + eps)).sum())

def evaluate_model(y_true, mean_pred, errorbar):
    score = Score._score_phase_tmp(
        true_cosmo=y_true,
        infer_cosmo=mean_pred,
        errorbar=errorbar
    )
    mse = np.sum((y_true - mean_pred) ** 2) / y_true.size
    relative_l2 = relative_l2_error_np(mean_pred, y_true) / len(y_true)
    return {
        'score': score,
        'mse': mse,
        'relative_l2': relative_l2
    }

# ====================== File Operations ======================
def extract_val_score(log_path):
    if not os.path.exists(log_path):
        return None
    last_score = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = VAL_SCORE_PATTERN.search(line)
            if match:
                last_score = float(match.group(1))
    return last_score

def load_json_data(json_path):
    if not os.path.exists(json_path):
        return None, None
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        means = np.array(data["means"], dtype=np.float64)
        errorbars = np.array(data["errorbars"], dtype=np.float64)
        return means, errorbars
    except:
        return None, None

def collect_all_json_files_by_type(root_dirs, json_types=["val_predictions.json", "train_predictions.json", "test_predictions.json"]):
    """Collect all JSON files of different types with their validation scores"""
    json_data = {jtype: [] for jtype in json_types}
    val_scores = {}
    
    for root in root_dirs:
        for dirpath, dirnames, filenames in os.walk(root):
            # Collect validation scores from log
            log_path = os.path.join(dirpath, "log", "training.log")
            val_score = extract_val_score(log_path)
            
            # Collect each JSON type
            for jtype in json_types:
                if jtype in filenames:
                    json_path = os.path.join(dirpath, jtype)
                    means, err = load_json_data(json_path)
                    if means is not None and err is not None:
                        json_data[jtype].append({
                            'path': json_path,
                            'means': means,
                            'errorbars': err,
                            'val_score': val_score if val_score else -np.inf,
                            'source_dir': dirpath,
                            'dir_hash': dirpath
                        })
                        
                        if dirpath not in val_scores:
                            val_scores[dirpath] = val_score if val_score else -np.inf
    
    return json_data, val_scores

def compute_ensemble_score(json_list, indices, y_true):
    """Compute ensemble score by averaging multiple JSON files"""
    if not indices:
        return -np.inf, None, None, None
    
    means_list = [json_list[i]['means'] for i in indices]
    err_list = [json_list[i]['errorbars'] for i in indices]
    
    avg_means = np.mean(np.stack(means_list, axis=0), axis=0)
    avg_err = np.mean(np.stack(err_list, axis=0), axis=0)
    
    metrics = evaluate_model(y_true=y_true, mean_pred=avg_means, errorbar=avg_err)
    return np.mean(metrics['score']), metrics, avg_means, avg_err

# ====================== Improved Greedy Strategy ======================
def strategy_improved_greedy_with_beam(json_list, y_true, beam_width=3, max_models=15, max_iterations=50):
    """
    Improved Greedy with Beam Search:
    - Maintains top-k candidates instead of single path
    - Explores multiple promising branches simultaneously
    - Allows model removal to escape local optima
    """
    print("\n[Improved Strategy] Greedy with Beam Search (width={})".format(beam_width))
    
    all_indices = set(range(len(json_list)))
    
    # Initialize: Find top-k single models
    single_scores = []
    for idx in range(len(json_list)):
        score, _, _, _ = compute_ensemble_score(json_list, [idx], y_true)
        single_scores.append((score, [idx]))
    
    # Start beam with top beam_width single models
    beam = sorted(single_scores, key=lambda x: x[0], reverse=True)[:beam_width]
    best_overall_score = beam[0][0]
    best_overall_result = {'indices': beam[0][1], 'score': beam[0][0]}
    
    print(f"  Initialized beam with top-{beam_width} single models")
    print(f"  Initial best score: {best_overall_score:.6f}")
    
    iteration = 0
    while iteration < max_iterations and best_overall_result['indices'][0] >= 0:
        iteration += 1
        new_beam = []
        
        print(f"\n  Iteration {iteration}:")
        print(f"    Current beam size: {len(beam)}")
        
        # For each candidate in beam
        for beam_score, beam_indices in beam:
            remaining = list(all_indices - set(beam_indices))
            
            # Try adding each remaining model
            candidates_add = []
            if len(beam_indices) < max_models:
                for idx in remaining:
                    new_indices = beam_indices + [idx]
                    score, metrics, means, err = compute_ensemble_score(json_list, new_indices, y_true)
                    candidates_add.append((score, new_indices, 'add', idx))
            
            # Try removing each model in current ensemble
            candidates_remove = []
            if len(beam_indices) > 1:
                for i, model_idx in enumerate(beam_indices):
                    new_indices = beam_indices[:i] + beam_indices[i+1:]
                    score, metrics, means, err = compute_ensemble_score(json_list, new_indices, y_true)
                    candidates_remove.append((score, new_indices, 'remove', model_idx))
            
            # Combine and sort candidates
            all_candidates = candidates_add + candidates_remove
            if all_candidates:
                best_candidate = max(all_candidates, key=lambda x: x[0])
                new_beam.append((best_candidate[0], best_candidate[1]))
        
        # Keep top beam_width from all candidates
        new_beam = sorted(set([(s, tuple(sorted(idx))) for s, idx in new_beam]), 
                         key=lambda x: x[0], reverse=True)[:beam_width]
        new_beam = [(s, list(idx)) for s, idx in new_beam]
        beam = new_beam
        
        current_best = beam[0][0]
        print(f"    Best score in beam: {current_best:.6f}")
        
        if current_best > best_overall_score:
            best_overall_score = current_best
            best_overall_result = {
                'indices': beam[0][1],
                'score': current_best,
                'iteration': iteration
            }
            print(f"    ✓ New best found! Score: {best_overall_score:.6f}")
        
        # Check convergence
        if len(set(tuple(sorted(idx)) for _, idx in beam)) == 1:
            print(f"    Beam converged at iteration {iteration}")
            break
    
    # Compute final metrics
    score, metrics, means, err = compute_ensemble_score(json_list, best_overall_result['indices'], y_true)
    best_overall_result['metrics'] = metrics
    best_overall_result['means'] = means
    best_overall_result['err'] = err
    best_overall_result['score'] = score
    
    return best_overall_result

def strategy_greedy_with_random_restarts(json_list, y_true, num_restarts=3, max_models=15, max_steps=50):
    """
    Greedy with Random Restarts:
    - Run greedy search multiple times from different starting points
    - Select globally best solution
    - Reduces likelihood of being stuck in local optima
    """
    print("\n[Improved Strategy] Greedy with Random Restarts (restarts={})".format(num_restarts))
    
    np.random.seed(42)
    all_results = []
    
    for restart_idx in range(num_restarts):
        print(f"\n  Restart {restart_idx + 1}/{num_restarts}")
        
        # Random starting model
        start_idx = np.random.randint(0, len(json_list))
        selected = [start_idx]
        remaining = set(range(len(json_list))) - {start_idx}
        
        start_score, _, _, _ = compute_ensemble_score(json_list, selected, y_true)
        print(f"    Starting from model {start_idx} (score: {start_score:.6f})")
        
        best_restart_score = start_score
        best_restart_indices = selected.copy()
        
        step = 0
        while step < max_steps and len(selected) < max_models and remaining:
            step += 1
            
            # Find best model to add
            best_addition_score = best_restart_score
            best_idx_to_add = None
            
            for idx in list(remaining):
                test_indices = selected + [idx]
                score, _, _, _ = compute_ensemble_score(json_list, test_indices, y_true)
                if score > best_addition_score:
                    best_addition_score = score
                    best_idx_to_add = idx
            
            # If no improvement, try removing worst model
            if best_idx_to_add is None and len(selected) > 1:
                best_removal_score = best_restart_score
                best_idx_to_remove = None
                
                for i, model_idx in enumerate(selected):
                    test_indices = selected[:i] + selected[i+1:]
                    score, _, _, _ = compute_ensemble_score(json_list, test_indices, y_true)
                    if score > best_removal_score:
                        best_removal_score = score
                        best_idx_to_remove = i
                
                if best_idx_to_remove is not None:
                    removed_model = selected.pop(best_idx_to_remove)
                    remaining.add(removed_model)
                    best_restart_score = best_removal_score
                    best_restart_indices = selected.copy()
                    print(f"    Step {step}: Removed model, new score: {best_restart_score:.6f}")
            else:
                # Add new model
                if best_idx_to_add is not None:
                    selected.append(best_idx_to_add)
                    remaining.remove(best_idx_to_add)
                    best_restart_score = best_addition_score
                    best_restart_indices = selected.copy()
                    if step % 5 == 0 or step < 3:
                        print(f"    Step {step}: Added model {best_idx_to_add}, score: {best_restart_score:.6f}")
                else:
                    break
        
        print(f"    Final restart score: {best_restart_score:.6f} ({len(best_restart_indices)} models)")
        all_results.append({
            'restart_idx': restart_idx,
            'score': best_restart_score,
            'indices': best_restart_indices
        })
    
    # Select best result across all restarts
    best_result = max(all_results, key=lambda x: x['score'])
    print(f"\n  Best result from restart {best_result['restart_idx'] + 1}")
    print(f"  Global best score: {best_result['score']:.6f}")
    
    # Compute final metrics
    score, metrics, means, err = compute_ensemble_score(json_list, best_result['indices'], y_true)
    best_result['metrics'] = metrics
    best_result['means'] = means
    best_result['err'] = err
    best_result['score'] = score
    
    return best_result

def strategy_greedy_with_removal(json_list, y_true, max_models=15, max_iterations=1000):
    """
    Greedy with Model Removal:
    - Standard greedy adding, but with ability to remove underperforming models
    - Periodically evaluates and removes worst contributors
    - More flexible than pure greedy
    """
    print("\n[Improved Strategy] Greedy with Model Removal")
    
    all_indices = set(range(len(json_list)))
    selected = []
    
    best_overall_score = -np.inf
    best_overall_indices = []
    
    iteration = 0
    add_mode = True  # Start in add mode
    
    while iteration < max_iterations:
        iteration += 1
        
        if add_mode:
            # Try to add new models
            remaining = list(all_indices - set(selected))
            
            if not remaining or len(selected) >= max_models:
                # Switch to removal mode
                add_mode = False
                print(f"  Switching to removal mode at iteration {iteration}")
                continue
            
            best_addition_score = -np.inf if not selected else None
            best_idx_to_add = None
            
            for idx in remaining:
                test_indices = selected + [idx]
                score, _, _, _ = compute_ensemble_score(json_list, test_indices, y_true)
                
                if best_idx_to_add is None:
                    best_addition_score = score
                    best_idx_to_add = idx
                elif score > best_addition_score:
                    best_addition_score = score
                    best_idx_to_add = idx
            
            if best_idx_to_add is not None:
                selected.append(best_idx_to_add)
                score, _, _, _ = compute_ensemble_score(json_list, selected, y_true)
                
                if iteration % 3 == 0 or iteration <= 3:
                    print(f"  Iteration {iteration}: Added model {best_idx_to_add}, score: {np.mean(score):.6f}")
                
                if np.mean(score) > best_overall_score:
                    best_overall_score = np.mean(score)
                    best_overall_indices = selected.copy()
        
        else:
            # Try to remove underperforming models
            if len(selected) <= 1:
                break
            
            # Calculate individual contribution of each model
            best_removal_score = -np.inf
            best_idx_to_remove = None
            
            for i in range(len(selected)):
                test_indices = selected[:i] + selected[i+1:]
                score, _, _, _ = compute_ensemble_score(json_list, test_indices, y_true)
                score_val = np.mean(score) if score is not None else -np.inf
                
                if score_val > best_removal_score:
                    best_removal_score = score_val
                    best_idx_to_remove = i
            
            if best_idx_to_remove is not None and best_removal_score > best_overall_score * 0.98:
                # Remove if score loss is < 2%
                removed = selected.pop(best_idx_to_remove)
                score, _, _, _ = compute_ensemble_score(json_list, selected, y_true)
                print(f"  Iteration {iteration}: Removed model {removed}, new score: {np.mean(score):.6f}")
                
                if np.mean(score) > best_overall_score:
                    best_overall_score = np.mean(score)
                    best_overall_indices = selected.copy()
            else:
                # Try adding again
                add_mode = True
                if not (all_indices - set(selected)):
                    break
    
    print(f"  Final ensemble size: {len(best_overall_indices)}")
    print(f"  Final best score: {best_overall_score:.6f}")
    
    # Compute final metrics
    score, metrics, means, err = compute_ensemble_score(json_list, best_overall_indices, y_true)
    
    return {
        'indices': best_overall_indices,
        'score': score,
        'metrics': metrics,
        'means': means,
        'err': err
    }

# ====================== Main Execution ======================
def run_improved_greedy_search(val_json_name="val_predictions.json"):
    print("=" * 70)
    print("IMPROVED GREEDY ENSEMBLE SEARCH (400 Models)")
    print("=" * 70)
    
    # Step 1: Collect all JSON files
    print("\n[Step 1] Collecting all JSON files from ROOT_DIRS...")
    json_data, val_scores = collect_all_json_files_by_type(ROOT_DIRS)
    json_list = json_data[val_json_name]
    print(f"Found {len(json_list)} valid JSON files")
    print(f"  - Validation: {len(json_data['val_predictions.json'])}")
    print(f"  - Training: {len(json_data['train_predictions.json'])}")
    print(f"  - Testing: {len(json_data['test_predictions.json'])}")
    
    if len(json_list) == 0:
        print("No JSON files found!")
        return None
    
    # Sort by validation score
    json_list_sorted = sorted(json_list, key=lambda x: x['val_score'], reverse=True)
    print("\nTop 10 models by validation score:")
    for i, item in enumerate(json_list_sorted[:10]):
        print(f"  {i+1}. Val Score: {item['val_score']:.6f}, Path: {item['source_dir']}")
    
    # Step 2: Load validation labels
    print("\n[Step 2] Loading validation labels...")
    label_val = Utility.load_np(data_dir=DATA_DIR, file_name="label_val.npy")
    Nval = label_val.shape[0] * label_val.shape[1]
    y_val = label_val.reshape(Nval, 5)[:, :2]
    print(f"Loaded validation labels: {y_val.shape}")
    
    # Step 3: Run three improved greedy strategies
    print("\n[Step 3] Running improved greedy strategies...\n")
    results = {}
    
    results['beam_search'] = strategy_improved_greedy_with_beam(json_list, y_val, beam_width=16, max_models=50)
    results['random_restarts'] = strategy_greedy_with_random_restarts(json_list, y_val, num_restarts=16, max_models=50)
    results['with_removal'] = strategy_greedy_with_removal(json_list, y_val, max_models=50)
    
    # Step 4: Find best overall result
    print("\n" + "=" * 70)
    print("SEARCH RESULTS SUMMARY")
    print("=" * 70)
    
    best_overall = None
    best_overall_score = -np.inf
    
    for strategy_name, result in results.items():
        if result is not None:
            avg_score = np.mean(result['score'])
            print(f"\n{strategy_name}:")
            print(f"  Score: {avg_score:.6f}")
            print(f"  MSE: {result['metrics']['mse']:.8f}")
            print(f"  Relative L2: {result['metrics']['relative_l2']:.8f}")
            print(f"  Number of models: {len(result['indices'])}")
            print(f"  Model indices: {result['indices']}")
            
            if avg_score > best_overall_score:
                best_overall_score = avg_score
                best_overall = (strategy_name, result)
    
    # Step 5: Prepare output data with model details
    print("\n" + "=" * 70)
    print(f"BEST RESULT: {best_overall[0]}")
    print("=" * 70)
    
    strategy_name, best_result = best_overall
    
    # Collect detailed model information
    model_details = []
    for idx in best_result['indices']:
        model_details.append({
            "index": idx,
            "source_dir": json_list[idx]['source_dir'],
            "val_score": float(json_list[idx]['val_score']) if json_list[idx]['val_score'] != -np.inf else None,
            "val_predictions_path": json_list[idx]['path'],
            "train_predictions_path": os.path.join(json_list[idx]['source_dir'], "train_predictions.json"),
            "test_predictions_path": os.path.join(json_list[idx]['source_dir'], "test_predictions.json")
        })
    
    output_data = {
        "means": best_result['means'].tolist(),
        "errorbars": best_result['err'].tolist(),
        "strategy": strategy_name,
        "model_indices": best_result['indices'],
        "ensemble_score": float(np.mean(best_result['score'])),
        "mse": float(best_result['metrics']['mse']),
        "relative_l2": float(best_result['metrics']['relative_l2']),
        "model_paths": [json_list[i]['source_dir'] for i in best_result['indices']],
        "model_details": model_details,
        "num_models": len(best_result['indices'])
    }

    print(f"Best Score: {best_overall_score:.6f}")
    
    return best_overall[0], best_result, output_data, json_list

def compute_ensemble_predictions(json_list, selected_indices):
    """Compute ensemble predictions for train, val, and test sets"""
    print(f"\n[Step 6] Computing ensemble predictions...")
    
    results = {}
    
    for pred_type in ['val_predictions.json', 'train_predictions.json', 'test_predictions.json']:
        print(f"  Processing {pred_type}...")
        
        means_list = []
        err_list = []
        
        for idx in selected_indices:
            source_dir = json_list[idx]['source_dir']
            pred_path = os.path.join(source_dir, pred_type)
            
            means, err = load_json_data(pred_path)
            if means is not None and err is not None:
                means_list.append(means)
                err_list.append(err)
            else:
                print(f"    Warning: Could not load {pred_type} from {source_dir}")
        
        if means_list:
            avg_means = np.mean(np.stack(means_list, axis=0), axis=0)
            avg_err = np.mean(np.stack(err_list, axis=0), axis=0)
            
            results[pred_type] = {
                "means": avg_means.tolist(),
                "errorbars": avg_err.tolist()
            }
        else:
            print(f"    Error: No valid {pred_type} found!")
    
    return results

if __name__ == "__main__":
    strategy_name, best_result, output_data, json_list = run_improved_greedy_search()
    
    print("\n" + "=" * 70)
    print("FINAL METRICS (Validation Set)")
    print("=" * 70)
    print(f"Strategy: {strategy_name}")
    print(f"Ensemble Score: {output_data['ensemble_score']:.6f}")
    print(f"MSE: {output_data['mse']:.8f}")
    print(f"Relative L2: {output_data['relative_l2']:.8f}")
    print(f"Number of Models: {len(output_data['model_indices'])}")
    print(f"Model Indices: {output_data['model_indices']}")
    
    # Step 6: Compute ensemble predictions for all three sets
    ensemble_results = compute_ensemble_predictions(json_list, output_data['model_indices'])
    
    # Step 7: Print detailed model information
    print("\n" + "=" * 70)
    print("DETAILED ENSEMBLE MODEL INFORMATION")
    print("=" * 70)
    print(f"\nTotal Models in Ensemble: {len(output_data['model_details'])}")
    print(f"Selection Strategy: {strategy_name}\n")
    
    for i, model_info in enumerate(output_data['model_details'], 1):
        print(f"Model {i}:")
        print(f"  Index: {model_info['index']}")
        print(f"  Validation Score: {model_info['val_score']}")
        print(f"  Source Directory: {model_info['source_dir']}")
        print(f"  Val Predictions: {model_info['val_predictions_path']}")
        print(f"  Train Predictions: {model_info['train_predictions_path']}")
        print(f"  Test Predictions: {model_info['test_predictions_path']}")
        print()
    
    # Step 8: Save ensemble predictions
    print("=" * 70)
    print("SAVING ENSEMBLE PREDICTIONS")
    print("=" * 70)
    
    output_prefix = "best_improved_greedy_ensemble"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for pred_type, data in ensemble_results.items():
        output_filename = pred_type.replace("predictions", f"{output_prefix}_predictions")
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"✓ Saved: {output_path}")
        print(f"  Means shape: {np.array(data['means']).shape}")
        print(f"  Errorbars shape: {np.array(data['errorbars']).shape}")
    
    # Save detailed model information
    model_info_path = os.path.join(OUTPUT_DIR, "improved_greedy_ensemble_details.json")
    with open(model_info_path, "w") as f:
        json.dump({
            "strategy": strategy_name,
            "num_models": len(output_data['model_details']),
            "ensemble_score": output_data['ensemble_score'],
            "mse": output_data['mse'],
            "relative_l2": output_data['relative_l2'],
            "model_details": output_data['model_details']
        }, f, indent=2)
    print(f"\n✓ Saved model details: {model_info_path}")
    
    print("\n" + "=" * 70)
    print("COMPLETE!")
    print("=" * 70)
    print(f"All ensemble predictions saved to: {OUTPUT_DIR}")
    print(f"Files created:")
    print(f"  - val_best_improved_greedy_ensemble_predictions.json")
    print(f"  - train_best_improved_greedy_ensemble_predictions.json")
    print(f"  - test_best_improved_greedy_ensemble_predictions.json")
    print(f"  - improved_greedy_ensemble_details.json")