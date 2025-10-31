import sys
import csv

def calculate_rmse(predictions_file, ground_truth_file):
    """Calculate RMSE between predictions and ground truth."""
    
    # Load predictions
    predictions = {}
    with open(predictions_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row['user_id'], row['business_id'])
            predictions[key] = float(row['prediction'])
    
    # Load ground truth and calculate errors
    squared_errors = []
    with open(ground_truth_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row['user_id'], row['business_id'])
            true_rating = float(row['stars'])
            
            if key in predictions:
                pred_rating = predictions[key]
                squared_error = (true_rating - pred_rating) ** 2
                squared_errors.append(squared_error)
    
    # Calculate RMSE
    mse = sum(squared_errors) / len(squared_errors)
    rmse = mse ** 0.5
    
    print(f"Total predictions: {len(predictions)}")
    print(f"Matched pairs: {len(squared_errors)}")
    print(f"RMSE: {rmse:.4f}")
    
    # Distribution of errors
    abs_errors = [(abs(predictions[key] - float(row['stars']))) 
                  for key, row in zip(predictions.keys(), 
                  csv.DictReader(open(ground_truth_file)))]
    
    print("\nError Distribution:")
    print(f"  >=0 and <1: {sum(1 for e in abs_errors if 0 <= e < 1)}")
    print(f"  >=1 and <2: {sum(1 for e in abs_errors if 1 <= e < 2)}")
    print(f"  >=2 and <3: {sum(1 for e in abs_errors if 2 <= e < 3)}")
    print(f"  >=3 and <4: {sum(1 for e in abs_errors if 3 <= e < 4)}")
    print(f"  >=4:        {sum(1 for e in abs_errors if e >= 4)}")
    
    # Check if passes baseline
    baseline = 1.00
    if rmse <= baseline:
        print(f"\n✓ PASSED! RMSE {rmse:.4f} <= {baseline}")
    else:
        print(f"\n✗ FAILED. RMSE {rmse:.4f} > {baseline}")
        print(f"  Need to improve by: {rmse - baseline:.4f}")
    
    return rmse

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python calculate_rmse.py <predictions_file> <ground_truth_file>")
        sys.exit(1)
    
    predictions_file = sys.argv[1]
    ground_truth_file = sys.argv[2]
    
    calculate_rmse(predictions_file, ground_truth_file)