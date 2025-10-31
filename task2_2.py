import sys
import json
import csv
import time
from xgboost import XGBRegressor
from datetime import datetime


def parse_date(date_string):
    """Parse date string and return days since epoch."""
    try:
        dt = datetime.strptime(date_string, '%Y-%m-%d')
        epoch = datetime(2000, 1, 1)
        return (dt - epoch).days
    except:
        return 0

#Note: Per Piazza post get user.json via the GDrive 
def load_user_features(filepath):
    """Load and extract user features."""
    user_features = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            user = json.loads(line.strip())
            user_id = user['user_id']
            
            yelping_since = parse_date(user.get('yelping_since', '2000-01-01'))
            
            user_features[user_id] = {
                'user_avg_stars': user.get('average_stars', 3.0),
                'user_review_count': user.get('review_count', 0),
                'user_useful': user.get('useful', 0),
                'user_funny': user.get('funny', 0),
                'user_cool': user.get('cool', 0),
                'user_fans': user.get('fans', 0),
                'user_account_age': yelping_since,
                'user_compliment_hot': user.get('compliment_hot', 0),
                'user_compliment_writer': user.get('compliment_writer', 0),
                'user_compliment_photos': user.get('compliment_photos', 0),
            }
    
    return user_features

#Same logic, for business.sjon
def load_business_features(filepath):
    """Load and extract business features."""
    business_features = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            business = json.loads(line.strip())
            business_id = business['business_id']
            
            # Parse categories
            categories = business.get('categories', '')
            num_categories = len(categories.split(',')) if categories else 0
            is_restaurant = 1 if categories and 'restaurant' in categories.lower() else 0
            
            business_features[business_id] = {
                'business_avg_stars': business.get('stars', 3.0),
                'business_review_count': business.get('review_count', 0),
                'business_is_open': business.get('is_open', 1),
                'business_latitude': business.get('latitude', 0.0),
                'business_longitude': business.get('longitude', 0.0),
                'business_num_categories': num_categories,
                'business_is_restaurant': is_restaurant,
            }
    
    return business_features


def load_training_data(filepath):
    """Load training data from yelp_train.csv."""
    training_data = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            training_data.append((
                row['user_id'],
                row['business_id'],
                float(row['stars'])
            ))
    
    return training_data


def compute_variances(reviews):
    """Compute rating variance for users and businesses."""
    from collections import defaultdict
    
    user_ratings = defaultdict(list)
    business_ratings = defaultdict(list)
    
    for user_id, business_id, rating in reviews:
        user_ratings[user_id].append(rating)
        business_ratings[business_id].append(rating)
    
    # Compute variance
    user_variance = {}
    for user_id, ratings in user_ratings.items():
        mean = sum(ratings) / len(ratings)
        variance = sum((r - mean) ** 2 for r in ratings) / len(ratings)
        user_variance[user_id] = variance
    
    business_variance = {}
    for business_id, ratings in business_ratings.items():
        mean = sum(ratings) / len(ratings)
        variance = sum((r - mean) ** 2 for r in ratings) / len(ratings)
        business_variance[business_id] = variance
    
    return user_variance, business_variance

#Create our feature vectors - similar to DSCI 552 work
def create_feature_vector(user_id, business_id, user_features, business_features,
                         user_variance, business_variance, global_avg):
    """Create feature vector for a user-business pair."""
    # Default user features
    default_user = {
        'user_avg_stars': global_avg,
        'user_review_count': 0,
        'user_useful': 0,
        'user_funny': 0,
        'user_cool': 0,
        'user_fans': 0,
        'user_account_age': 0,
        'user_compliment_hot': 0,
        'user_compliment_writer': 0,
        'user_compliment_photos': 0,
    }
    
    # Default business features
    default_business = {
        'business_avg_stars': global_avg,
        'business_review_count': 0,
        'business_is_open': 1,
        'business_latitude': 0.0,
        'business_longitude': 0.0,
        'business_num_categories': 0,
        'business_is_restaurant': 0,
    }
    
    # Get actual features or use defaults
    user_feat = user_features.get(user_id, default_user)
    business_feat = business_features.get(business_id, default_business)
    
    # Build feature list vector (order matters for XGBoost!)
    features = [
        user_feat['user_avg_stars'],
        user_feat['user_review_count'],
        user_feat['user_useful'],
        user_feat['user_funny'],
        user_feat['user_cool'],
        user_feat['user_fans'],
        user_feat['user_account_age'],
        user_feat['user_compliment_hot'],
        user_feat['user_compliment_writer'],
        user_feat['user_compliment_photos'],
        business_feat['business_avg_stars'],
        business_feat['business_review_count'],
        business_feat['business_is_open'],
        business_feat['business_latitude'],
        business_feat['business_longitude'],
        business_feat['business_num_categories'],
        business_feat['business_is_restaurant'],
        user_variance.get(user_id, 0.5),
        business_variance.get(business_id, 0.5),
        user_feat['user_avg_stars'] - business_feat['business_avg_stars'],  # diff
        (user_feat['user_avg_stars'] + business_feat['business_avg_stars']) / 2,  # avg
        user_feat['user_review_count'] / (business_feat['business_review_count'] + 1),  # ratio
    ]
    
    return features


if __name__ == '__main__':
    start_time = time.time()
    
    # Get command line arguments
    folder_path = sys.argv[1]
    test_file = sys.argv[2]
    output_file = sys.argv[3]
    
    print("Loading data files...")
    
    # Load user features
    user_features = load_user_features(f"{folder_path}/user.json")
    print(f"Loaded {len(user_features)} users")
    
    # Load business features
    business_features = load_business_features(f"{folder_path}/business.json")
    print(f"Loaded {len(business_features)} businesses")
    
    # Load training data
    training_data = load_training_data(f"{folder_path}/yelp_train.csv")
    print(f"Loaded {len(training_data)} training samples")
    
    # Compute global average
    global_avg = sum(r[2] for r in training_data) / len(training_data)
    print(f"Global average rating: {global_avg:.3f}")
    
    # Compute variances
    print("Computing statistics...")
    user_variance, business_variance = compute_variances(training_data)
    
    # Prepare training data
    print("Preparing training data...")
    X_train = []
    y_train = []
    
    for user_id, business_id, rating in training_data:
        features = create_feature_vector(
            user_id, business_id,
            user_features, business_features,
            user_variance, business_variance,
            global_avg
        )
        X_train.append(features)
        y_train.append(rating)
    
    print(f"Training data size: {len(X_train)} samples, {len(X_train[0])} features")
    
    # Train XGBoost model
    print("\nTraining XGBoost model...")
    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    
    #fit model so it can "learn"
    model.fit(X_train, y_train)
    
    # Evaluate on training data
    #Remember from 552 and data sciecne ing eneral: Never train on test/validation dat...that's cheating!
    train_pred = model.predict(X_train)
    train_rmse = (sum((y_train[i] - train_pred[i]) ** 2 for i in range(len(y_train))) / len(y_train)) ** 0.5
    print(f"Training RMSE: {train_rmse:.4f}")
    
    # Load test data
    print("\nLoading test data...")
    test_pairs = []
    with open(test_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_pairs.append((row['user_id'], row['business_id']))
    
    print(f"Test data loaded: {len(test_pairs)} pairs")
    
    # Prepare test data
    print("Preparing test data...")
    X_test = []
    
    for user_id, business_id in test_pairs:
        features = create_feature_vector(
            user_id, business_id,
            user_features, business_features,
            user_variance, business_variance,
            global_avg
        )
        X_test.append(features)
    
    # Make predictions
    print("Making predictions...")
    predictions = model.predict(X_test)
    
    # Clamp predictions to [1, 5] for stability
    predictions = [max(1.0, min(5.0, p)) for p in predictions]
    
    # Write output
    print("Writing output...")
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['user_id', 'business_id', 'prediction'])
        for (user_id, business_id), pred in zip(test_pairs, predictions):
            writer.writerow([user_id, business_id, pred])
    
    end_time = time.time()
    print(f"\nTotal runtime: {end_time - start_time:.2f} seconds")
    print(f"Output written to {output_file}")
    
    # Print prediction statistics...pray they are good
    print(f"\nPrediction statistics:")
    print(f"  Min: {min(predictions):.3f}")
    print(f"  Max: {max(predictions):.3f}")
    print(f"  Avg: {sum(predictions)/len(predictions):.3f}")