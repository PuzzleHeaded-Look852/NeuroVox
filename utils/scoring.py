import numpy as np

def calculate_risk_score(features):
    """
    ENHANCED: Multi-dimensional risk scoring with weighted components.
    
    Scoring Domains:
    1. Speech Production (25 points) - Rate, pausing, prosody
    2. Semantic Content (30 points) - Concept recall, information density
    3. Language Coherence (25 points) - Topic adherence, organization
    4. Linguistic Quality (20 points) - Vocabulary, syntax, fluency
    """
    
    score = 0
    flags = []
    subscores = {}
    
    # Extract all metrics
    speech_rate = features['acoustic']['speech_rate']
    pause_ratio = features['acoustic']['pause_ratio']
    pitch_jitter = features['acoustic']['pitch_stats']['jitter']
    
    concept_score = features['advanced']['concept_score']
    coherence = features['advanced']['coherence_score']
    organization = features['advanced']['organization_score']
    info_density = features['advanced']['info_density']
    
    ttr = features['linguistic']['ttr']
    disfluency_ratio = features['linguistic']['disfluencies']['disfluency_ratio']
    avg_tree_depth = features['syntax']['avg_tree_depth']
    avg_sent_length = features['syntax']['avg_sentence_length']
    
    # ========== DOMAIN 1: SPEECH PRODUCTION (25 points) ==========
    production_score = 0
    
    # Speech Rate (10 points)
    if speech_rate < 1.5:
        production_score += 10
        flags.append("Severely Reduced Speech Rate")
    elif speech_rate < 1.8:
        production_score += 6
        flags.append("Reduced Speech Rate")
    elif speech_rate < 2.2:
        production_score += 2
    
    # Pause Ratio (10 points)
    if pause_ratio > 0.45:
        production_score += 10
        flags.append("Excessive Pausing")
    elif pause_ratio > 0.35:
        production_score += 6
        flags.append("Abnormal Pausing")
    elif pause_ratio > 0.25:
        production_score += 2
    
    # Pitch Jitter / Voice Quality (5 points)
    if pitch_jitter > 30:
        production_score += 5
        flags.append("High Voice Instability")
    elif pitch_jitter > 20:
        production_score += 3
    
    subscores['speech_production'] = production_score
    score += production_score
    
    # ========== DOMAIN 2: SEMANTIC CONTENT (30 points) ==========
    semantic_score = 0
    
    # Concept Recall - CRITICAL (20 points)
    if concept_score < 0.3:
        semantic_score += 20
        flags.append("Severe Memory Impairment")
    elif concept_score < 0.4:
        semantic_score += 15
        flags.append("Severe Information Loss")
    elif concept_score < 0.5:
        semantic_score += 10
        flags.append("Moderate Information Loss")
    elif concept_score < 0.6:
        semantic_score += 6
        flags.append("Missed Key Concepts")
    elif concept_score < 0.7:
        semantic_score += 3
    
    # Information Density (10 points)
    if info_density < 0.35:
        semantic_score += 10
        flags.append("Low Information Content")
    elif info_density < 0.45:
        semantic_score += 6
    elif info_density < 0.55:
        semantic_score += 3
    
    subscores['semantic_content'] = semantic_score
    score += semantic_score
    
    # ========== DOMAIN 3: LANGUAGE COHERENCE (25 points) ==========
    coherence_score_points = 0
    
    # Topic Coherence (15 points)
    if coherence < 0.55:
        coherence_score_points += 15
        flags.append("Severe Topic Drift")
    elif coherence < 0.65:
        coherence_score_points += 10
        flags.append("Low Topic Adherence")
    elif coherence < 0.75:
        coherence_score_points += 5
    
    # Response Organization (10 points)
    if organization < 0.3:
        coherence_score_points += 10
        flags.append("Disorganized Narrative")
    elif organization < 0.5:
        coherence_score_points += 6
    elif organization < 0.65:
        coherence_score_points += 3
    
    subscores['coherence'] = coherence_score_points
    score += coherence_score_points
    
    # ========== DOMAIN 4: LINGUISTIC QUALITY (20 points) ==========
    linguistic_score = 0
    
    # Lexical Diversity / Vocabulary (8 points)
    if ttr < 0.35:
        linguistic_score += 8
        flags.append("Very Repetitive Speech")
    elif ttr < 0.45:
        linguistic_score += 5
        flags.append("Repetitive Vocabulary")
    elif ttr < 0.55:
        linguistic_score += 2
    
    # Disfluencies (7 points)
    if disfluency_ratio > 0.20:
        linguistic_score += 7
        flags.append("Severe Disfluencies")
    elif disfluency_ratio > 0.15:
        linguistic_score += 5
        flags.append("Frequent Disfluencies")
    elif disfluency_ratio > 0.10:
        linguistic_score += 2
    
    # Syntactic Complexity (5 points)
    # Very simple sentences may indicate decline
    if avg_tree_depth < 2.0:
        linguistic_score += 5
        flags.append("Simplified Grammar")
    elif avg_tree_depth < 3.0:
        linguistic_score += 3
    
    subscores['linguistic_quality'] = linguistic_score
    score += linguistic_score
    
    # ========== COMPOSITE RISK CALCULATION ==========
    # Cap score at 100
    score = min(score, 100)
    
    # Calculate composite subscores (as percentages)
    subscores_percent = {
        "speech_production": (production_score / 25) * 100,
        "semantic_content": (semantic_score / 30) * 100,
        "coherence": (coherence_score_points / 25) * 100,
        "linguistic_quality": (linguistic_score / 20) * 100
    }
    
    # Determine Risk Level with refined thresholds
    if score < 20:
        level = "Excellent (Healthy)"
        color = "#00ffa3"  # Green
        recommendation = "No concerns detected. Continue regular monitoring."
    elif score < 35:
        level = "Good (Low Risk)"
        color = "#00d9ff"  # Cyan
        recommendation = "Minor variations within normal range. No immediate action needed."
    elif score < 50:
        level = "Fair (Mild Concern)"
        color = "#ffb800"  # Orange
        recommendation = "Some indicators suggest mild cognitive changes. Consider follow-up in 3-6 months."
    elif score < 65:
        level = "Concerning (Moderate Risk)"
        color = "#ff8c00"  # Dark Orange
        recommendation = "Multiple biomarkers indicate concern. Recommend clinical evaluation within 1-2 months."
    elif score < 80:
        level = "High Risk"
        color = "#ff3366"  # Red
        recommendation = "Significant cognitive markers detected. Recommend immediate clinical evaluation."
    else:
        level = "Critical Alert"
        color = "#d10000"  # Dark Red
        recommendation = "Multiple severe indicators present. Urgent clinical evaluation strongly recommended."
    
    # Generate detailed interpretation
    interpretation = generate_interpretation(subscores_percent, flags, features)
    
    return {
        "score": int(score),
        "level": level,
        "color": color,
        "flags": flags,
        "subscores": subscores,
        "subscores_percent": subscores_percent,
        "recommendation": recommendation,
        "interpretation": interpretation,
        "severity": get_severity_breakdown(score)
    }

def generate_interpretation(subscores_percent, flags, features):
    """
    Generate human-readable interpretation of results.
    """
    interpretation = []
    
    # Speech Production
    if subscores_percent['speech_production'] > 60:
        interpretation.append("Speech production shows significant impairment with reduced fluency and abnormal pausing patterns.")
    elif subscores_percent['speech_production'] > 30:
        interpretation.append("Mild speech production concerns noted, including some hesitation or reduced rate.")
    else:
        interpretation.append("Speech production is within normal limits with good fluency and rate.")
    
    # Semantic Content
    if subscores_percent['semantic_content'] > 60:
        interpretation.append("Memory recall is significantly impaired - many key scene elements were not mentioned.")
    elif subscores_percent['semantic_content'] > 30:
        interpretation.append("Some difficulty with information recall - several important details were missed.")
    else:
        interpretation.append("Good memory recall with most key scene elements identified.")
    
    # Coherence
    if subscores_percent['coherence'] > 60:
        interpretation.append("Narrative shows poor organization and significant topic drift.")
    elif subscores_percent['coherence'] > 30:
        interpretation.append("Some difficulty maintaining topic focus and narrative coherence.")
    else:
        interpretation.append("Well-organized narrative with good topic adherence.")
    
    # Linguistic Quality
    if subscores_percent['linguistic_quality'] > 60:
        interpretation.append("Language shows reduced complexity with repetitive vocabulary and frequent disfluencies.")
    elif subscores_percent['linguistic_quality'] > 30:
        interpretation.append("Some linguistic concerns including word-finding difficulties or simplified grammar.")
    else:
        interpretation.append("Rich vocabulary and complex grammatical structures demonstrate strong language skills.")
    
    return " ".join(interpretation)

def get_severity_breakdown(score):
    """
    Provide severity classification for different use cases.
    """
    if score < 35:
        return {
            "category": "Normal",
            "clinical_action": "None required",
            "follow_up": "Annual screening"
        }
    elif score < 50:
        return {
            "category": "Borderline",
            "clinical_action": "Monitor closely",
            "follow_up": "6-month reassessment"
        }
    elif score < 65:
        return {
            "category": "Mild Impairment",
            "clinical_action": "Clinical consultation recommended",
            "follow_up": "3-month reassessment"
        }
    elif score < 80:
        return {
            "category": "Moderate Impairment",
            "clinical_action": "Immediate clinical evaluation",
            "follow_up": "Monthly monitoring"
        }
    else:
        return {
            "category": "Severe Impairment",
            "clinical_action": "Urgent medical attention",
            "follow_up": "Weekly monitoring"
        }