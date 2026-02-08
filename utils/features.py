import ssl
# BYPASS SSL CERTIFICATE CHECK (Fix for Mac)
ssl._create_default_https_context = ssl._create_unverified_context

import librosa
import numpy as np
import whisper
import spacy
import warnings
import os
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
import re

# Suppress warnings
warnings.filterwarnings("ignore")

# Load NLP model (Medium model required for vectors)
try:
    nlp = spacy.load("en_core_web_md")
except:
    os.system("python -m spacy download en_core_web_md")
    nlp = spacy.load("en_core_web_md")

# Load Whisper model
model = whisper.load_model("base")

# --- ENHANCED CLINICAL DEFINITIONS ---
COOKIE_CONCEPTS = {
    # Characters
    "man": ["man", "father", "dad", "husband", "guy", "male", "adult"],
    "woman": ["woman", "mother", "mom", "lady", "wife", "female"],
    "boy": ["boy", "brother", "son", "kid", "child", "young"],
    "girl": ["girl", "sister", "daughter", "kid", "child", "young"],
    
    # Animals
    "dog": ["dog", "puppy", "pet", "hound", "canine"],
    "cat": ["cat", "kitten", "feline", "kitty"],
    
    # Objects & Actions - Kitchen (Inside)
    "dishes": ["dish", "plate", "cup", "washing", "drying", "scrubbing", "cleaning"],
    "sink": ["sink", "basin", "tap", "faucet", "water"],
    "overflow": ["overflow", "spill", "wet", "mess", "puddle", "floor", "flooding"],
    "cookies": ["cookie", "biscuit", "treat", "snack", "jar", "stealing", "taking"],
    "stool": ["stool", "chair", "seat", "tipping", "falling", "balance", "unstable"],
    
    # Objects & Actions - Yard (Outside)
    "mowing": ["mow", "lawnmower", "grass", "cutting", "yard", "garden", "lawn"],
    "phone": ["phone", "call", "talking", "cellphone", "mobile", "telephone"],
    "window": ["window", "outside", "view", "glass", "looking"],
    
    # Additional contextual elements
    "cabinets": ["cabinet", "cupboard", "shelf", "shelves", "storage"],
    "curtains": ["curtain", "drapes", "window covering"]
}

# Gold standard for comparison
GOLD_STANDARD_TEXT = """
A man is standing at the kitchen sink washing dishes, but he is distracted and the soapy water is overflowing onto the floor. 
Two children are stealing cookies behind him. A boy is balanced on a tipping stool, handing a cookie to a girl. 
A dog is on the floor eating a fallen cookie. 
Outside the window, a woman is mowing the lawn while talking on a cell phone, and a black cat is watching her from the fence.
"""

# --- CLINICAL LINGUISTIC PATTERNS (RED FLAGS) ---
FILLER_WORDS = ["um", "uh", "like", "you know", "well", "so", "actually", "basically", "literally"]
DISFLUENCY_PATTERNS = [
    r'\b(\w+)\s+\1\b',  # Word repetition (e.g., "the the")
    r'\b\w+\-\w+',       # Self-corrections (e.g., "boy-girl")
]

def calculate_prosody_features(y, sr):
    """
    Extract advanced prosody features for clinical assessment.
    """
    # 1. Energy/Intensity variance
    rms = librosa.feature.rms(y=y)[0]
    energy_variance = np.var(rms)
    
    # 2. Zero Crossing Rate (voice quality indicator)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = np.mean(zcr)
    
    # 3. Spectral features
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    
    # 4. MFCCs (voice quality, articulation)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)
    
    return {
        "energy_variance": float(energy_variance),
        "zcr_mean": float(zcr_mean),
        "spectral_centroid_mean": float(np.mean(spectral_centroids)),
        "spectral_rolloff_mean": float(np.mean(spectral_rolloff)),
        "mfcc_variability": float(np.mean(mfcc_std))
    }

def detect_disfluencies(transcript):
    """
    Detect speech disfluencies that may indicate cognitive issues.
    """
    disfluency_count = 0
    
    # Count filler words
    words = transcript.lower().split()
    filler_count = sum(1 for word in words if word in FILLER_WORDS)
    
    # Detect repetitions and self-corrections
    for pattern in DISFLUENCY_PATTERNS:
        matches = re.findall(pattern, transcript.lower())
        disfluency_count += len(matches)
    
    total_words = len(words)
    disfluency_ratio = (filler_count + disfluency_count) / total_words if total_words > 0 else 0
    
    return {
        "filler_count": filler_count,
        "disfluency_count": disfluency_count,
        "disfluency_ratio": float(disfluency_ratio),
        "total_words": total_words
    }

def calculate_semantic_richness(doc):
    """
    Calculate semantic richness using multiple metrics.
    """
    # 1. Lexical diversity (Type-Token Ratio)
    tokens = [token.text.lower() for token in doc if token.is_alpha]
    ttr = len(set(tokens)) / len(tokens) if len(tokens) > 0 else 0
    
    # 2. Content word ratio (nouns, verbs, adjectives vs function words)
    content_words = [token for token in doc if token.pos_ in ['NOUN', 'VERB', 'ADJ', 'ADV']]
    content_ratio = len(content_words) / len(doc) if len(doc) > 0 else 0
    
    # 3. Unique entities mentioned
    entities = set([ent.text.lower() for ent in doc.ents])
    entity_count = len(entities)
    
    # 4. Average word length (complexity indicator)
    avg_word_length = np.mean([len(token.text) for token in doc if token.is_alpha]) if len(doc) > 0 else 0
    
    return {
        "ttr": float(ttr),
        "content_ratio": float(content_ratio),
        "entity_count": entity_count,
        "avg_word_length": float(avg_word_length)
    }

def calculate_syntactic_complexity(doc):
    """
    Analyze syntactic complexity - simpler structures may indicate decline.
    """
    sentences = list(doc.sents)
    
    if len(sentences) == 0:
        return {
            "avg_sentence_length": 0,
            "avg_tree_depth": 0,
            "clause_density": 0,
            "dependency_distance": 0
        }
    
    # 1. Average sentence length
    sent_lengths = [len(sent) for sent in sentences]
    avg_sent_length = np.mean(sent_lengths)
    
    # 2. Average dependency tree depth
    tree_depths = []
    for sent in sentences:
        def get_depth(token, depth=0):
            if list(token.children):
                return max([get_depth(child, depth + 1) for child in token.children])
            return depth
        tree_depths.append(get_depth(sent.root))
    avg_tree_depth = np.mean(tree_depths) if tree_depths else 0
    
    # 3. Clause density (subordinate clauses)
    clause_markers = ['that', 'which', 'who', 'when', 'where', 'because', 'although', 'if']
    clause_count = sum(1 for token in doc if token.text.lower() in clause_markers)
    clause_density = clause_count / len(sentences) if len(sentences) > 0 else 0
    
    # 4. Average dependency distance (longer = more complex)
    dep_distances = []
    for token in doc:
        if token.head != token:
            dep_distances.append(abs(token.i - token.head.i))
    avg_dep_distance = np.mean(dep_distances) if dep_distances else 0
    
    return {
        "avg_sentence_length": float(avg_sent_length),
        "avg_tree_depth": float(avg_tree_depth),
        "clause_density": float(clause_density),
        "dependency_distance": float(avg_dep_distance)
    }

def calculate_temporal_coherence(doc):
    """
    Analyze temporal flow and narrative coherence.
    """
    sentences = list(doc.sents)
    
    if len(sentences) < 2:
        return {"sentence_similarity": 0, "coherence_variance": 0}
    
    # Calculate similarity between consecutive sentences
    similarities = []
    for i in range(len(sentences) - 1):
        sim = sentences[i].similarity(sentences[i + 1])
        similarities.append(sim)
    
    # High variance = jumping between unrelated topics
    coherence_variance = np.var(similarities) if similarities else 0
    avg_similarity = np.mean(similarities) if similarities else 0
    
    return {
        "sentence_similarity": float(avg_similarity),
        "coherence_variance": float(coherence_variance)
    }

def extract_features(audio_path):
    """
    ENHANCED: Comprehensive multi-modal feature extraction pipeline.
    """
    # 1. Load Audio
    y, sr = librosa.load(audio_path)
    duration = librosa.get_duration(y=y, sr=sr)
    
    # --- ENHANCED ACOUSTIC ANALYSIS ---
    # Silence detection
    non_silent_intervals = librosa.effects.split(y, top_db=20)
    total_non_silent_duration = sum([(i[1] - i[0]) / sr for i in non_silent_intervals])
    pause_ratio = (duration - total_non_silent_duration) / duration if duration > 0 else 0
    
    # Pitch analysis (enhanced)
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    f0_clean = f0[~np.isnan(f0)]
    
    pitch_stats = {
        "mean": float(np.mean(f0_clean)) if len(f0_clean) > 0 else 0,
        "std": float(np.std(f0_clean)) if len(f0_clean) > 0 else 0,
        "range": float(np.ptp(f0_clean)) if len(f0_clean) > 0 else 0,
        "jitter": float(np.std(f0_clean)) if len(f0_clean) > 0 else 0  # Approximation
    }
    
    # Prosody features
    prosody = calculate_prosody_features(y, sr)
    
    # Speaking rate (words per second)
    result = model.transcribe(audio_path)
    transcript = result["text"].strip()
    
    # --- ENHANCED LINGUISTIC ANALYSIS ---
    doc = nlp(transcript)
    word_count = len([token for token in doc if token.is_alpha])
    speech_rate = word_count / duration if duration > 0 else 0
    
    # Disfluency detection
    disfluencies = detect_disfluencies(transcript)
    
    # Semantic richness
    semantic_metrics = calculate_semantic_richness(doc)
    
    # Syntactic complexity
    syntax_metrics = calculate_syntactic_complexity(doc)
    
    # Temporal coherence
    temporal_metrics = calculate_temporal_coherence(doc)
    
    # --- CLINICAL CONCEPT EXTRACTION ---
    found_concepts = []
    missing_concepts = []
    concept_details = {}
    
    transcript_lemmas = [token.lemma_.lower() for token in doc]
    transcript_text_lower = transcript.lower()
    
    for concept, synonyms in COOKIE_CONCEPTS.items():
        found = False
        matched_terms = []
        
        for syn in synonyms:
            if syn in transcript_text_lower or syn in transcript_lemmas:
                found = True
                matched_terms.append(syn)
        
        if found:
            found_concepts.append(concept)
            concept_details[concept] = matched_terms
        else:
            missing_concepts.append(concept)
    
    concept_score = len(found_concepts) / len(COOKIE_CONCEPTS)
    
    # --- SEMANTIC COHERENCE (Vector Similarity) ---
    gold_doc = nlp(GOLD_STANDARD_TEXT)
    coherence_score = doc.similarity(gold_doc)
    
    # --- SENTIMENT & EMOTIONAL TONE ---
    blob = TextBlob(transcript)
    sentiment_polarity = blob.sentiment.polarity
    sentiment_subjectivity = blob.sentiment.subjectivity
    
    # --- INFORMATION DENSITY ---
    # Ratio of content words to total words
    info_density = semantic_metrics['content_ratio']
    
    # --- RESPONSE ORGANIZATION SCORE ---
    # Measures if they follow a logical structure
    # Higher sentence similarity + lower variance = better organization
    organization_score = temporal_metrics['sentence_similarity'] * (1 - temporal_metrics['coherence_variance'])
    
    return {
        "duration": duration,
        "transcript": transcript,
        "word_count": word_count,
        
        "acoustic": {
            "pause_ratio": float(pause_ratio),
            "speech_rate": float(speech_rate),
            "pitch_stats": pitch_stats,
            "prosody": prosody
        },
        
        "linguistic": {
            "ttr": semantic_metrics['ttr'],
            "content_ratio": semantic_metrics['content_ratio'],
            "entity_count": semantic_metrics['entity_count'],
            "avg_word_length": semantic_metrics['avg_word_length'],
            "disfluencies": disfluencies
        },
        
        "syntax": syntax_metrics,
        
        "advanced": {
            "found_concepts": found_concepts,
            "missing_concepts": missing_concepts,
            "concept_details": concept_details,
            "concept_score": float(concept_score),
            "coherence_score": float(coherence_score),
            "organization_score": float(organization_score),
            "sentiment": float(sentiment_polarity),
            "sentiment_subjectivity": float(sentiment_subjectivity),
            "info_density": float(info_density),
            "temporal_coherence": temporal_metrics
        },
        
        "clinical_flags": {
            "high_pause_ratio": pause_ratio > 0.35,
            "low_speech_rate": speech_rate < 1.8,
            "high_disfluency": disfluencies['disfluency_ratio'] > 0.15,
            "low_concept_recall": concept_score < 0.5,
            "poor_coherence": coherence_score < 0.65,
            "high_pitch_variability": pitch_stats['jitter'] > 20,
            "low_lexical_diversity": semantic_metrics['ttr'] < 0.45
        }
    }