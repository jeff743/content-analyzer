"""
Gates 1-3: Voice Fingerprint, Scoring Engine, Brand Protection
"""

import json
from typing import List, Dict, Tuple
from text_processor import TextProcessor, MetricsCalculator, PhraseDatabase


class VoiceFingerprintAnalyzer:
    """
    Gate 1: Voice Fingerprint Analysis
    Extract structural characteristics from reference samples.
    """

    def __init__(self):
        self.processor = TextProcessor()
        self.calculator = MetricsCalculator()

    def analyze_reference_samples(self, sample_texts: List[str]) -> Dict:
        """
        Analyze multiple reference samples to build voice fingerprint.
        
        Args:
            sample_texts: List of reference writing samples
        
        Returns:
            Dictionary containing baseline metrics
        """
        combined_text = ' '.join(sample_texts)
        sentences = self.processor.extract_sentences(combined_text)
        
        # Sentence rhythm analysis
        sentence_lengths = [self.processor.sentence_length_words(s) for s in sentences]
        
        short_sentences = [l for l in sentence_lengths if l < 10]
        long_sentences = [l for l in sentence_lengths if l > 25]
        
        # Rhetorical pattern analysis
        question_count = sum(1 for s in sentences if '?' in s)
        contrast_markers = ['but', 'yet', 'however', 'although', 'though']
        contrast_count = sum(
            1 for s in combined_text.lower().split() 
            if s.rstrip(',.;:') in contrast_markers
        )
        
        # Punctuation baseline
        em_dash_count = self.processor.count_punctuation(combined_text, r'—')
        
        # Topic-based analysis (simple keyword detection)
        topic_registers = self._analyze_topic_registers(sample_texts)
        
        fingerprint = {
            'baseline_metrics': {
                'sentence_stats': {
                    'mean_length': self.calculator.mean(sentence_lengths),
                    'std_dev': self.calculator.standard_deviation(sentence_lengths),
                    'short_ratio': self.calculator.density(len(short_sentences), len(sentences)),
                    'long_ratio': self.calculator.density(len(long_sentences), len(sentences)),
                    'alternation_score': self._calculate_alternation_score(sentence_lengths),
                    'min_length': min(sentence_lengths) if sentence_lengths else 0,
                    'max_length': max(sentence_lengths) if sentence_lengths else 0
                },
                'rhetorical_patterns': {
                    'question_rate': self.calculator.density(question_count, len(sentences)) * 100,
                    'contrast_pivot_rate': self.calculator.density(
                        contrast_count, len(combined_text.split())
                    ) * 100,
                    'em_dash_per_1000': (em_dash_count / len(combined_text.split())) * 1000
                },
                'topic_registers': topic_registers,
                'domain_synthesis_score': self._calculate_domain_synthesis(sample_texts)
            },
            'confidence': min(1.0, len(sample_texts) / 5),  # More samples = more confidence
            'recommendation': 'Fingerprint established. Ready for draft comparison.'
        }
        
        return fingerprint

    def compare_draft_to_baseline(self, draft: str, baseline: Dict) -> Dict:
        """
        Compare a draft against established baseline fingerprint.
        
        Returns deviation metrics.
        """
        sentences = self.processor.extract_sentences(draft)
        sentence_lengths = [self.processor.sentence_length_words(s) for s in sentences]
        
        baseline_mean = baseline['baseline_metrics']['sentence_stats']['mean_length']
        baseline_std = baseline['baseline_metrics']['sentence_stats']['std_dev']
        
        draft_mean = self.calculator.mean(sentence_lengths)
        draft_std = self.calculator.standard_deviation(sentence_lengths)
        
        comparison = {
            'sentence_rhythm': {
                'baseline_mean': baseline_mean,
                'draft_mean': draft_mean,
                'deviation': abs(draft_mean - baseline_mean),
                'baseline_std': baseline_std,
                'draft_std': draft_std,
                'uniformity_deviation': abs(draft_std - baseline_std)
            },
            'match_quality': self._calculate_match_quality(draft_mean, baseline_mean, 
                                                            draft_std, baseline_std)
        }
        
        return comparison

    def _calculate_alternation_score(self, lengths: List[int]) -> float:
        """
        Calculate how well sentences alternate between short and long.
        Score: 0 = no alternation, 1 = perfect alternation
        """
        if len(lengths) < 2:
            return 0.0
        
        alternations = 0
        for i in range(len(lengths) - 1):
            is_short_i = lengths[i] < 10
            is_short_next = lengths[i + 1] < 10
            
            # Alternation occurs when one is short and other is not
            if is_short_i != is_short_next:
                alternations += 1
        
        return alternations / (len(lengths) - 1)

    def _analyze_topic_registers(self, samples: List[str]) -> Dict:
        """
        Identify topic domains and their sentiment/tone characteristics.
        """
        # Simple keyword-based topic detection
        topics = {
            'technology': ['ai', 'technology', 'software', 'algorithm', 'system', 'digital'],
            'business': ['business', 'strategy', 'revenue', 'market', 'sales', 'growth'],
            'personal_growth': ['growth', 'development', 'journey', 'habit', 'mindset', 'discipline']
        }
        
        combined = ' '.join(samples).lower()
        registers = {}
        
        for topic, keywords in topics.items():
            keyword_count = sum(combined.count(kw) for kw in keywords)
            registers[topic] = {
                'presence_score': min(1.0, keyword_count / 50),  # Normalize
                'density': keyword_count / len(combined.split())
            }
        
        return registers

    def _calculate_domain_synthesis(self, samples: List[str]) -> float:
        """
        Measure cross-domain synthesis (how well ideas connect across domains).
        Simple version: check if multiple topics appear in same sample.
        """
        topics = {
            'technology': ['ai', 'technology', 'system'],
            'business': ['business', 'strategy', 'market'],
            'personal': ['growth', 'journey', 'habit']
        }
        
        cross_domain_score = 0.0
        sample_count = 0
        
        for sample in samples:
            sample_lower = sample.lower()
            topics_present = sum(
                1 for topic_keywords in topics.values()
                if any(kw in sample_lower for kw in topic_keywords)
            )
            
            if topics_present > 1:
                cross_domain_score += (topics_present - 1) / 2
            sample_count += 1
        
        return min(1.0, cross_domain_score / max(sample_count, 1))

    def _calculate_match_quality(self, draft_mean: float, baseline_mean: float,
                                draft_std: float, baseline_std: float) -> float:
        """
        Calculate how well draft matches baseline fingerprint (0-1 scale).
        """
        mean_deviation = abs(draft_mean - baseline_mean) / (baseline_mean + 1)
        std_deviation = abs(draft_std - baseline_std) / (baseline_std + 1)
        
        # Penalize deviations
        deviation_score = 1.0 - (mean_deviation * 0.5 + std_deviation * 0.5)
        return max(0.0, min(1.0, deviation_score))


class ScoringEngine:
    """
    Gate 2: Quantitative AI Detection Scoring
    Returns 0-100 score measuring likelihood of AI generation.
    Threshold: 25 = rewrite recommended
    """

    def __init__(self, threshold: int = 25):
        self.processor = TextProcessor()
        self.calculator = MetricsCalculator()
        self.phrase_db = PhraseDatabase()
        self.threshold = threshold

    def score_draft(self, draft: str) -> Dict:
        """
        Score a draft for AI detection likelihood.
        
        Returns:
            Dictionary with score (0-100) and component breakdown
        """
        sentences = self.processor.extract_sentences(draft)
        words = self.processor.extract_words(draft)
        word_count = len(words)
        
        # Component scores
        repetition_score = self._score_repetition(draft)
        uniformity_score = self._score_sentence_uniformity(sentences)
        hedging_score = self._score_hedging_language(draft, sentences)
        filler_score = self._score_filler_openings(sentences)
        passive_score = self._score_passive_voice(draft)
        balanced_score = self._score_balanced_neutrality(draft)
        
        # Total score (0-100)
        component_scores = {
            'repetition': repetition_score,
            'sentence_uniformity': uniformity_score,
            'hedging': hedging_score,
            'filler_openings': filler_score,
            'passive_voice': passive_score,
            'balanced_neutrality': balanced_score
        }
        
        total_score = sum(component_scores.values())
        
        # Determine status
        status = 'PASS'
        if total_score >= self.threshold:
            status = 'REWRITE_RECOMMENDED'
        elif total_score >= 15:
            status = 'REVIEW_RECOMMENDED'
        
        return {
            'gate': 'scoring_engine',
            'score': int(total_score),
            'threshold': self.threshold,
            'status': status,
            'component_scores': component_scores,
            'primary_issues': self._generate_issues(component_scores, sentences),
            'confidence': min(0.95, word_count / 500),  # Higher word count = more confidence
            'word_count': word_count
        }

    STOP_WORDS = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'this', 'that', 'these', 'those', 'it', 'its',
        'you', 'your', 'i', 'my', 'we', 'our', 'they', 'their', 'he', 'she',
        'his', 'her', 'as', 'if', 'not', 'from', 'up', 'about', 'into', 'so',
        'than', 'too', 'very', 'just', 'more', 'also', 'when', 'where', 'which',
        'who', 'what', 'how', 'all', 'each', 'every', 'both', 'few', 'most',
        'other', 'some', 'such', 'no', 'nor', 'only', 'same', 'can', 'then',
        'out', 'one', 'there', 'them', 'after', 'before', 'between', 'through',
        'during', 'because', 'while', 'here', 'now', 'even', 'like', 'over',
        'still', 'back', 'way', 'well', 'get', 'us'
    }

    def _score_repetition(self, text: str) -> int:
        """Detect and score bigram/trigram repetition (0-25 points).
        Only counts n-grams containing at least one content word to avoid
        flagging common function-word pairs in all English prose.
        """
        bigrams = self.processor.extract_ngrams(text, 2)
        trigrams = self.processor.extract_ngrams(text, 3)

        def has_content_word(ngram: str) -> bool:
            return any(w not in self.STOP_WORDS for w in ngram.split())

        bigrams = [bg for bg in bigrams if has_content_word(bg)]
        trigrams = [tg for tg in trigrams if has_content_word(tg)]

        bigram_frequency = {}
        for bg in bigrams:
            bigram_frequency[bg] = bigram_frequency.get(bg, 0) + 1

        trigram_frequency = {}
        for tg in trigrams:
            trigram_frequency[tg] = trigram_frequency.get(tg, 0) + 1

        # Raised thresholds: content bigrams appearing >4x, trigrams >2x
        repetitive_bigrams = sum(1 for count in bigram_frequency.values() if count > 4)
        repetitive_trigrams = sum(1 for count in trigram_frequency.values() if count > 2)

        score = min(25, (repetitive_bigrams * 2 + repetitive_trigrams * 3))
        return int(score)

    def _score_sentence_uniformity(self, sentences: List[str]) -> int:
        """Low variance in sentence length is AI hallmark (0-25 points)."""
        lengths = [self.processor.sentence_length_words(s) for s in sentences]
        
        if len(lengths) < 2:
            return 0
        
        std_dev = self.calculator.standard_deviation(lengths)
        mean_length = self.calculator.mean(lengths)
        
        # AI typically has std_dev < 3, humans > 5
        # Map low variance to high score
        if std_dev < 2:
            return 25
        elif std_dev < 3:
            return 20
        elif std_dev < 4:
            return 12
        elif std_dev < 5:
            return 6
        else:
            return 0

    def _score_hedging_language(self, text: str, sentences: List[str]) -> int:
        """Excessive hedging is AI pattern (0-20 points)."""
        hedging_sentences = 0
        
        for sentence in sentences:
            tokens = self.phrase_db.find_hedging_tokens(sentence)
            if tokens:
                hedging_sentences += 1
        
        # Percentage of sentences with hedges
        percentage = self.calculator.density(hedging_sentences, len(sentences)) * 100
        
        # AI pattern: > 15%, humans: 2-5%
        if percentage > 15:
            return 20
        elif percentage > 10:
            return 15
        elif percentage > 7:
            return 10
        elif percentage > 4:
            return 5
        else:
            return 0

    def _score_filler_openings(self, sentences: List[str]) -> int:
        """Filler opening phrases (0-15 points)."""
        filler_count = sum(
            1 for s in sentences 
            if self.phrase_db.find_filler_openings(s)
        )
        
        # More than 3 fillers = high score
        if filler_count > 5:
            return 15
        elif filler_count > 3:
            return 10
        elif filler_count > 1:
            return 5
        else:
            return 0

    def _score_passive_voice(self, text: str) -> int:
        """Passive voice usage (0-10 points). AI uses 18-25%, humans 8-12%."""
        # Simple heuristic: look for "was", "were", "is being", etc.
        passive_markers = ['was ', 'were ', ' is being', ' are being', ' been ']
        passive_count = sum(text.lower().count(marker) for marker in passive_markers)
        
        total_words = len(self.processor.extract_words(text))
        passive_percentage = (passive_count / (total_words / 100)) if total_words > 0 else 0
        
        if passive_percentage > 20:
            return 10
        elif passive_percentage > 15:
            return 6
        elif passive_percentage > 12:
            return 3
        else:
            return 0

    def _score_balanced_neutrality(self, text: str) -> int:
        """Excessive balanced/neutral phrasing (0-5 points)."""
        neutral_markers = ['on one hand', 'on the other hand', 'conversely',
                          'similarly', 'as well as', 'not only', 'while also',
                          'in addition to', 'at the same time', 'balanced approach']

        neutral_count = sum(text.lower().count(marker) for marker in neutral_markers)
        total_words = len(self.processor.extract_words(text))
        neutral_density = (neutral_count / (total_words / 100)) if total_words > 0 else 0

        if neutral_density > 3:
            return 5
        elif neutral_density > 1:
            return 3
        else:
            return 0

    def _generate_issues(self, component_scores: Dict, sentences: List[str]) -> List[str]:
        """Generate human-readable issues from component scores."""
        issues = []
        
        lengths = [self.processor.sentence_length_words(s) for s in sentences]
        std_dev = self.calculator.standard_deviation(lengths) if lengths else 0
        
        if component_scores['sentence_uniformity'] > 10:
            issues.append(f"Sentence length variance too low (std_dev: {std_dev:.1f})")
        
        if component_scores['repetition'] > 10:
            issues.append("High repetition in word pairs or phrases detected")
        
        if component_scores['hedging'] > 10:
            issues.append("Hedging language frequency above baseline")
        
        if component_scores['filler_openings'] > 5:
            issues.append("Filler opening phrases detected")
        
        return issues[:3]  # Return top 3 issues


class BrandProtectionFilter:
    """
    Gate 3: Brand Protection Filter
    Evaluates content against five questions to ensure brand safety.
    """

    def __init__(self):
        self.processor = TextProcessor()

    def evaluate_content(self, draft: str) -> Dict:
        """
        Evaluate content against five brand protection questions.
        
        Returns:
            Dictionary with verdicts and reasoning
        """
        questions = self._build_evaluation_questions()
        
        verdicts = []
        passing_count = 0
        
        for question in questions:
            verdict = self._evaluate_question(draft, question)
            verdicts.append(verdict)
            if verdict['verdict']:
                passing_count += 1
        
        status = 'PASS' if passing_count >= 5 else 'REWRITE_RECOMMENDED'

        return {
            'gate': 'brand_protection',
            'total_score': passing_count,
            'minimum_threshold': 5,
            'status': status,
            'questions': verdicts,
            'recommendation': self._generate_recommendation(passing_count, verdicts)
        }

    def _build_evaluation_questions(self) -> List[Dict]:
        """Define the five evaluation questions."""
        return [
            {
                'id': 1,
                'question': 'Would someone be more likely to hire me after reading this?',
                'positive_indicators': ['expertise', 'methodology', 'results', 'authority', 'specificity'],
                'negative_indicators': ['vague', 'uncertain', 'generic', 'unsubstantiated']
            },
            {
                'id': 2,
                'question': 'Would a founder share this with their cofounder?',
                'positive_indicators': ['insight', 'strategy', 'contrarian', 'novel', 'actionable'],
                'negative_indicators': ['obvious', 'cliché', 'surface-level', 'generic']
            },
            {
                'id': 3,
                'question': 'Could a competitor screenshot this and use it against me?',
                'positive_indicators': ['specific', 'attributed', 'sourced', 'fact-based'],
                'negative_indicators': ['false claims', 'unverified', 'exaggeration', 'weak']
            },
            {
                'id': 4,
                'question': 'Does the reader finish feeling you\'re ahead of or behind them?',
                'positive_indicators': ['authority', 'expertise', 'sophistication', 'forward-looking'],
                'negative_indicators': ['uncertainty', 'weakness', 'following trends', 'catching up']
            },
            {
                'id': 5,
                'question': 'Does this earn the right to charge premium rates?',
                'positive_indicators': ['specific solution', 'methodology', 'proprietary', 'depth'],
                'negative_indicators': ['commodity', 'generic', 'surface', 'interchangeable']
            }
        ]

    def _evaluate_question(self, draft: str, question: Dict) -> Dict:
        """
        Evaluate a single question against the draft.
        Uses simple heuristic matching of positive/negative indicators.
        """
        draft_lower = draft.lower()
        
        positive_hits = sum(
            draft_lower.count(indicator) 
            for indicator in question['positive_indicators']
        )
        
        negative_hits = sum(
            draft_lower.count(indicator) 
            for indicator in question['negative_indicators']
        )
        
        # Simple decision: more positive than negative = pass
        verdict = positive_hits > negative_hits
        
        return {
            'id': question['id'],
            'question': question['question'],
            'verdict': verdict,
            'positive_signals': positive_hits,
            'negative_signals': negative_hits,
            'reasoning': self._generate_reasoning(question['id'], verdict, draft)
        }

    def _generate_reasoning(self, question_id: int, verdict: bool, draft: str) -> str:
        """Generate explanation for verdict."""
        reasoning_map = {
            1: "Demonstrates expertise and authority signals" if verdict else "Lacks clear methodology or expertise",
            2: "Contains actionable insight and contrarian perspective" if verdict else "Offers surface-level or obvious advice",
            3: "Makes specific, sourced, fact-based claims" if verdict else "Makes vague or unsubstantiated claims",
            4: "Positions you as a forward-thinking authority" if verdict else "Suggests uncertainty or following rather than leading",
            5: "Offers specific, differentiated value proposition" if verdict else "Reads as commodity advice"
        }
        
        return reasoning_map.get(question_id, "Unable to assess")

    def _generate_recommendation(self, passing_count: int, verdicts: List[Dict]) -> str:
        """Generate actionable recommendation."""
        if passing_count == 5:
            return "Excellent. Content is brand-safe and positioning-strong."
        else:
            failed = [v for v in verdicts if not v['verdict']]
            return f"Rewrite recommended. All five questions must pass. Focus on: {', '.join(['Q' + str(v['id']) for v in failed])}"