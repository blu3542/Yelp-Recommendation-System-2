import sys
import json
import csv
import time
import math
from collections import defaultdict
from xgboost import XGBRegressor
from datetime import datetime


# ==================== ITEM-BASED CF CODE ====================
#This is the FIRST PART of our hybrid (remember we will tune using method 1 alpha)

def parse_training_data_cf(train_data):
    """Parse training data for CF."""
    business_users = defaultdict(dict)
    user_businesses = defaultdict(dict)
    
    for user_id, business_id, rating in train_data:
        rating = float(rating)
        business_users[business_id][user_id] = rating
        user_businesses[user_id][business_id] = rating
    
    business_avg = {b: sum(ratings.values()) / len(ratings) 
                    for b, ratings in business_users.items()}
    user_avg = {u: sum(ratings.values()) / len(ratings) 
                for u, ratings in user_businesses.items()}
    
    all_ratings = [r for b in business_users.values() for r in b.values()]
    global_avg = sum(all_ratings) / len(all_ratings)
    
    user_bias = {u: user_avg[u] - global_avg for u in user_avg}
    business_bias = {b: business_avg[b] - global_avg for b in business_avg}
    
    return business_users, user_businesses, business_avg, user_avg, global_avg, user_bias, business_bias


def compute_pearson_similarity(ratings1, ratings2, user_avg):
    """Compute adjusted cosine similarity."""
    common_users = set(ratings1.keys()) & set(ratings2.keys())
    
    if len(common_users) == 0:
        return 0.0
    
    numerator = 0.0
    sum_sq1 = 0.0
    sum_sq2 = 0.0
    
    for user in common_users:
        user_mean = user_avg.get(user, 3.0)
        centered1 = ratings1[user] - user_mean
        centered2 = ratings2[user] - user_mean
        
        numerator += centered1 * centered2
        sum_sq1 += centered1 ** 2
        sum_sq2 += centered2 ** 2
    
    denom = math.sqrt(sum_sq1) * math.sqrt(sum_sq2)
    
    if denom == 0:
        return 0.0
    
    return numerator / denom


def get_baseline(user_id, business_id, global_avg, user_bias, business_bias):
    """Compute baseline prediction."""
    baseline = global_avg
    baseline += user_bias.get(user_id, 0.0)
    baseline += business_bias.get(business_id, 0.0)
    return baseline


def predict_rating_cf(user_id, business_id, user_businesses, business_users,
                     user_avg, global_avg, user_bias, business_bias, sim_cache, top_n=40):
    """Predict rating using item-based CF with baselines."""
    baseline = get_baseline(user_id, business_id, global_avg, user_bias, business_bias)
    
    if user_id not in user_businesses or business_id not in business_users:
        return max(1.0, min(5.0, baseline)), 0  # Return (prediction, num_neighbors)
    
    user_rated = user_businesses[user_id]
    weighted_deviations = []
    
    for rated_biz, user_rating in user_rated.items():
        if rated_biz == business_id:
            continue
        
        cache_key = tuple(sorted([business_id, rated_biz]))
        
        if cache_key in sim_cache:
            sim = sim_cache[cache_key]
        else:
            sim = compute_pearson_similarity(
                business_users[business_id],
                business_users[rated_biz],
                user_avg
            )
            sim_cache[cache_key] = sim
        
        rated_baseline = get_baseline(user_id, rated_biz, global_avg, user_bias, business_bias)
        deviation = user_rating - rated_baseline
        abs_sim = abs(sim)
        
        if abs_sim > 0:
            weighted_deviations.append((abs_sim, sim * deviation))
    
    if not weighted_deviations:
        return max(1.0, min(5.0, baseline)), 0
    
    weighted_deviations.sort(reverse=True, key=lambda x: x[0])
    top_deviations = weighted_deviations[:top_n]
    
    numerator = sum(abs_sim * signed_dev for abs_sim, signed_dev in top_deviations)
    denominator = sum(abs_sim for abs_sim, signed_dev in top_deviations)
    
    if denominator == 0:
        return max(1.0, min(5.0, baseline)), 0
    
    predicted_deviation = numerator / denominator
    prediction = baseline + predicted_deviation
    
    return max(1.0, min(5.0, prediction)), len(top_deviations)


# ==================== XGBOOST CODE ====================
#Part 2 of our hybrid approach

def parse_date(date_string):
    """Parse date string."""
    try:
        dt = datetime.strptime(date_string, '%Y-%m-%d')
        epoch = datetime(2000, 1, 1)
        return (dt - epoch).days
    except:
        return 0


def load_user_features(filepath):
    """Load user features (simplified for speed)."""
    user_features = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            user = json.loads(line.strip())
            user_id = user['user_id']
            
            user_features[user_id] = {
                'user_avg_stars': user.get('average_stars', 3.0),
                'user_review_count': user.get('review_count', 0),
            }
    return user_features


def load_business_features(filepath):
    """Load business features (simplified for speed)."""
    business_features = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            business = json.loads(line.strip())
            business_id = business['business_id']
            
            business_features[business_id] = {
                'business_avg_stars': business.get('stars', 3.0),
                'business_review_count': business.get('review_count', 0),
            }
    return business_features


def create_feature_vector(user_id, business_id, user_features, business_features, global_avg):
    """Create simplified feature vector (fewer features = faster)."""
    default_user = {
        'user_avg_stars': global_avg,
        'user_review_count': 0,
    }
    
    default_business = {
        'business_avg_stars': global_avg,
        'business_review_count': 0,
    }
    
    user_feat = user_features.get(user_id, default_user)
    business_feat = business_features.get(business_id, default_business)
    
    # Simplified to 5 critical features only
    features = [
        user_feat['user_avg_stars'],
        user_feat['user_review_count'],
        business_feat['business_avg_stars'],
        business_feat['business_review_count'],
        user_feat['user_avg_stars'] - business_feat['business_avg_stars'],
    ]
    
    return features


# ==================== HYBRID SYSTEM ====================

def compute_adaptive_weight(num_neighbors, business_review_count, user_review_count):
    """
    Compute adaptive weight for CF vs XGBoost.
    Returns alpha where: final = alpha * CF + (1-alpha) * XGBoost
    
    High alpha (close to 1): Trust CF more
    Low alpha (close to 0): Trust XGBoost more
    """
    # Neighbor confidence: more neighbors = more CF confidence
    neighbor_confidence = min(num_neighbors / 50.0, 1.0)
    
    # Business confidence: more reviews = more trustworthy XGBoost features
    business_confidence = min(business_review_count / 100.0, 1.0)
    
    # User confidence: more reviews = more reliable patterns
    user_confidence = min(user_review_count / 50.0, 1.0)
    
    # If many neighbors, trust CF more
    # If business/user have many reviews, trust XGBoost more
    cf_weight = neighbor_confidence * 0.4
    xgb_weight = (business_confidence + user_confidence) / 2 * 0.6
    
    # Normalize to get alpha
    total = cf_weight + xgb_weight
    if total == 0:
        return 0.5  # Equal weight if no confidence
    
    alpha = cf_weight / total
    
    # Ensure alpha is in reasonable range [0.2, 0.8]
    alpha = max(0.2, min(0.8, alpha))
    
    return alpha


if __name__ == '__main__':
    start_time = time.time()
    
    folder_path = sys.argv[1]
    test_file = sys.argv[2]
    output_file = sys.argv[3]
    
    print("="*60)
    print("HYBRID RECOMMENDATION SYSTEM")
    print("="*60)
    
    # Load training data
    print("\n[1/6] Loading training data...")
    train_data = []
    with open(f"{folder_path}/yelp_train.csv", 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            train_data.append((row['user_id'], row['business_id'], float(row['stars'])))
    print(f"Loaded {len(train_data)} training samples")
    
    # Prepare CF model
    print("\n[2/6] Building item-based CF model...")
    business_users, user_businesses, business_avg, user_avg, global_avg, user_bias, business_bias = \
        parse_training_data_cf(train_data)
    sim_cache = {}
    print(f"Users: {len(user_avg)}, Businesses: {len(business_avg)}")
    
    # Load features for XGBoost
    print("\n[3/6] Loading features for XGBoost...")
    user_features = load_user_features(f"{folder_path}/user.json")
    business_features = load_business_features(f"{folder_path}/business.json")
    print(f"Loaded {len(user_features)} user profiles, {len(business_features)} business profiles")
    
    # Train XGBoost
    print("\n[4/6] Training XGBoost model...")
    X_train = []
    y_train = []
    for user_id, business_id, rating in train_data:
        features = create_feature_vector(user_id, business_id, user_features, business_features, global_avg)
        X_train.append(features)
        y_train.append(rating)
    
    xgb_model = XGBRegressor(
        n_estimators=30,  # Reduced for speed
        max_depth=4,      # Reduced for speed  
        learning_rate=0.2,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4
    )
    xgb_model.fit(X_train, y_train)
    print("XGBoost training complete")
    
    # Load test data
    print("\n[5/6] Loading test data...")
    test_pairs = []
    with open(test_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_pairs.append((row['user_id'], row['business_id']))
    print(f"Loaded {len(test_pairs)} test pairs")
    
    # Make hybrid predictions
    print("\n[6/6] Making hybrid predictions...")
    predictions = []
    
    for i, (user_id, business_id) in enumerate(test_pairs):
        
        # Get CF prediction
        cf_pred, num_neighbors = predict_rating_cf(
            user_id, business_id,
            user_businesses, business_users,
            user_avg, global_avg,
            user_bias, business_bias,
            sim_cache
        )
        
        # Get XGBoost prediction
        features = create_feature_vector(user_id, business_id, user_features, business_features, global_avg)
        xgb_pred = xgb_model.predict([features])[0]
        xgb_pred = max(1.0, min(5.0, xgb_pred))
        
        # Get metadata for adaptive weighting
        user_feat = user_features.get(user_id, {'user_review_count': 0})
        business_feat = business_features.get(business_id, {'business_review_count': 0})
        
        # Compute adaptive weight
        alpha = compute_adaptive_weight(
            num_neighbors,
            business_feat['business_review_count'],
            user_feat['user_review_count']
        )
        
        # Hybrid prediction
        hybrid_pred = alpha * cf_pred + (1 - alpha) * xgb_pred
        hybrid_pred = max(1.0, min(5.0, hybrid_pred))
        
        predictions.append((user_id, business_id, hybrid_pred))
    
    # Write output
    print("\nWriting output...")
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['user_id', 'business_id', 'prediction'])
        for user_id, business_id, pred in predictions:
            writer.writerow([user_id, business_id, pred])
    
    end_time = time.time()
    print(f"\nTotal runtime: {end_time - start_time:.2f} seconds")
    print(f"Output written to {output_file}")

    #Note: Remember do not submit any of the testing codes/csv's...only hw task script