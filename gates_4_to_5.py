"""
Gates 4-5: Voice Audit - Two-Pass Analysis
Pass 1: Generic phrase detection
Pass 2: Rhythmic and structural analysis
"""

import json
from typing import List, Dict, Tuple
from text_processor import TextProcessor, MetricsCalculator, PhraseDatabase


class VoiceAuditPass1:
    """
    Gate 4 - Pass 1: Generic Phrase Detection + Reference Voice Comparison
    Compares draft against the author's real writing samples to identify sentences
    that could have been written by anyone (low vocabulary overlap with reference).
    """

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

    def __init__(self):
        self.processor = TextProcessor()
        self.phrase_db = PhraseDatabase()
        self.calculator = MetricsCalculator()

    def analyze(self, draft: str, reference_samples: List[str] = None) -> Dict:
        """
        Scan draft for generic phrases and compare against reference voice.

        Pass 1 does two things as the spec requires:
        1. Find generic/templated phrasing not present in the author's reference writing.
        2. Flag sentences with low vocabulary overlap with the reference samples —
           sentences that 'could have been written by anyone.'
        """
        sentences = self.processor.extract_sentences(draft)

        # Build reference vocabulary from real writing samples
        ref_vocab = set()
        baseline_phrase_set = set()
        if reference_samples:
            ref_combined = ' '.join(reference_samples)
            ref_words = self.processor.extract_words(ref_combined)
            ref_vocab = {
                w.lower() for w in ref_words
                if w.lower() not in self.STOP_WORDS and len(w) > 3
            }
            baseline_phrases = self._find_generic_phrases(ref_combined)
            baseline_phrase_set = {p['phrase'].lower() for p in baseline_phrases}

        # Generic phrase check (filtered against reference whitelist)
        generic_phrases = self._find_generic_phrases(draft)
        new_generic_phrases = [
            p for p in generic_phrases
            if p['phrase'].lower() not in baseline_phrase_set
        ]

        # Voice match: flag sentences whose content words barely overlap reference vocab
        voice_mismatch_sentences = []
        if ref_vocab:
            for sentence in sentences:
                content_words = [
                    w.lower() for w in self.processor.extract_words(sentence)
                    if w.lower() not in self.STOP_WORDS and len(w) > 3
                ]
                if len(content_words) < 3:
                    continue
                overlap = sum(1 for w in content_words if w in ref_vocab) / len(content_words)
                if overlap < 0.20:
                    voice_mismatch_sentences.append({
                        'sentence': sentence[:100] + ('...' if len(sentence) > 100 else ''),
                        'voice_overlap': round(overlap, 2),
                        'issue': 'Low vocabulary overlap with reference writing — could have been written by anyone'
                    })

        mismatch_rate = len(voice_mismatch_sentences) / len(sentences) if sentences else 0
        voice_match_status = 'PASS' if mismatch_rate <= 0.20 else 'REVIEW_REQUIRED'

        generic_fail = len(new_generic_phrases) > 2
        voice_fail = mismatch_rate > 0.20
        status = 'REVIEW_REQUIRED' if (generic_fail or voice_fail) else 'PASS'

        return {
            'gate': 'voice_audit_pass_1',
            'generic_phrases_found': len(new_generic_phrases),
            'threshold': 2,
            'status': status,
            'findings': self._format_findings(new_generic_phrases, sentences),
            'voice_match': {
                'reference_vocab_size': len(ref_vocab),
                'sentences_checked': len(sentences),
                'mismatch_count': len(voice_mismatch_sentences),
                'mismatch_rate': round(mismatch_rate, 2),
                'flagged_sentences': voice_mismatch_sentences[:3],
                'status': voice_match_status,
                'verdict': (
                    'Writing vocabulary aligns with reference samples.'
                    if mismatch_rate <= 0.20
                    else f'{len(voice_mismatch_sentences)} sentence(s) diverge significantly from your reference voice.'
                )
            },
            'template_analysis': self._analyze_template_structure(draft, sentences),
            'self_reference_analysis': self._analyze_self_reference(draft, sentences),
            'recommendation': self._generate_recommendation(len(new_generic_phrases), voice_mismatch_sentences)
        }

    def _find_generic_phrases(self, text: str) -> List[Dict]:
        """
        Find known generic/template phrases.
        """
        matches = self.phrase_db.find_generic_phrases(text)
        return matches

    def _analyze_template_structure(self, draft: str, sentences: List[str]) -> Dict:
        """
        Detect if content follows standard template structure.
        Standard: Problem -> Industry context -> Gap -> Solution -> CTA
        """
        # Look for common structure markers
        problem_indicators = ['problem', 'challenge', 'issue', 'struggle', 'fail', 'wrong', 'doesn\'t work']
        context_indicators = ['industry', 'market', 'trend', 'research', 'study', 'data']
        solution_indicators = ['solution', 'approach', 'method', 'way', 'system', 'process']
        action_indicators = ['you', 'action', 'step', 'here\'s', 'start', 'begin']
        
        draft_lower = draft.lower()
        
        # Count indicator matches
        problem_hits = sum(draft_lower.count(ind) for ind in problem_indicators)
        context_hits = sum(draft_lower.count(ind) for ind in context_indicators)
        solution_hits = sum(draft_lower.count(ind) for ind in solution_indicators)
        action_hits = sum(draft_lower.count(ind) for ind in action_indicators)
        
        # Calculate structure adherence (0-1)
        total_words = len(self.processor.extract_words(draft))
        structure_score = min(1.0, (problem_hits + context_hits + solution_hits + action_hits) / max(total_words / 100, 1))
        
        # Detect paragraph structure (should vary)
        paragraphs = self.processor.extract_paragraphs(draft)
        paragraph_lengths = [len(self.processor.extract_words(p)) for p in paragraphs]
        
        structure_variety = self.calculator.standard_deviation(paragraph_lengths) / self.calculator.mean(paragraph_lengths) if paragraph_lengths else 0
        
        return {
            'structure_adherence': min(1.0, structure_score),
            'template_detected': 'standard_problem_solution' if structure_score > 0.7 else 'custom',
            'paragraph_structure_variety': min(1.0, structure_variety),
            'verdict': 'Some templating present, acceptable range.' if structure_score < 0.8 else 'High template adherence detected.'
        }

    def _analyze_self_reference(self, draft: str, sentences: List[str]) -> Dict:
        """
        Analyze self-referential language.
        """
        self_reference_markers = ['i ', 'i\'', 'my ', 'me ', 'myself', 'we ', 'our ', 'us ']
        
        self_ref_count = sum(
            draft.lower().count(marker) 
            for marker in self_reference_markers
        )
        
        total_words = len(self.processor.extract_words(draft))
        density = (self_ref_count / total_words * 1000) if total_words > 0 else 0
        
        threshold = 8.0  # Max acceptable density per 1000 words
        
        return {
            'self_reference_count': self_ref_count,
            'density_per_1000_words': density,
            'threshold': threshold,
            'verdict': 'Excessive self-reference' if density > threshold else 'Balanced self-reference'
        }

    def _format_findings(self, phrases: List[Dict], sentences: List[str]) -> List[Dict]:
        """
        Format findings with locations in sentences.
        """
        findings = []
        
        for phrase_match in phrases[:5]:  # Top 5 findings
            location_sentence = self._find_sentence_containing(phrase_match, sentences)
            
            findings.append({
                'phrase': phrase_match['phrase'],
                'location': location_sentence,
                'severity': 'high' if phrase_match['category'] == 'filler_opening' else 'medium',
                'baseline_frequency': 0,
                'recommendation': 'Remove or rewrite as direct statement.'
            })
        
        return findings

    def _find_sentence_containing(self, phrase_match: Dict, sentences: List[str]) -> str:
        """Find which sentence contains the phrase."""
        phrase = phrase_match['phrase'].lower()
        
        for i, sentence in enumerate(sentences):
            if phrase in sentence.lower():
                return f"Paragraph {i // 3 + 1}, Sentence {i % 3 + 1}"
        
        return "Location unknown"

    def _generate_recommendation(self, generic_count: int, voice_mismatches: list) -> str:
        """Generate actionable recommendation."""
        issues = []
        if generic_count > 2:
            issues.append(f"{generic_count} generic phrases detected")
        if len(voice_mismatches) > 0:
            issues.append(f"{len(voice_mismatches)} sentence(s) with low reference voice overlap")
        if not issues:
            return "Pass. Writing matches reference voice with no generic phrasing detected."
        return f"Review required: {'; '.join(issues)}. Rewrite flagged sentences to sound more specifically like you."


class VoiceAuditPass2:
    """
    Gate 5 - Pass 2: Rhythmic and Structural Analysis
    Catches subtle AI tells—prose that reads fine but feels assembled rather than thought through.
    """

    def __init__(self):
        self.processor = TextProcessor()
        self.calculator = MetricsCalculator()

    def analyze(self, draft: str, reference_samples: List[str] = None) -> Dict:
        """
        Perform deep structural analysis of prose quality.
        Baseline metrics from reference samples are used to calibrate rhythm and
        opinion scoring — so 'flat' and 'cautious' are measured relative to how
        the author actually writes, not against generic fixed thresholds.
        """
        sentences = self.processor.extract_sentences(draft)

        # Build baseline from reference samples first so analyses can use it
        baseline_rhythm = None
        baseline_opinion = None
        if reference_samples:
            ref_sentences = []
            for sample in reference_samples:
                ref_sentences.extend(self.processor.extract_sentences(sample))
            ref_combined = ' '.join(reference_samples)
            baseline_rhythm = self._analyze_rhythm(ref_sentences)
            baseline_opinion = self._analyze_opinionated_framing(ref_combined, ref_sentences)

        # Run analyses, passing baselines so they score relative to the author's own writing
        rhythm_analysis = self._analyze_rhythm_vs_baseline(sentences, baseline_rhythm)
        clause_analysis = self._analyze_clause_structure(sentences)
        idea_analysis = self._analyze_idea_flow(sentences)
        opinion_analysis = self._analyze_opinionated_framing_vs_baseline(draft, sentences, baseline_opinion)

        authenticity = self._calculate_authenticity_score(
            rhythm_analysis, clause_analysis, idea_analysis, opinion_analysis
        )

        status = 'PASS_WITH_NOTES' if authenticity > 0.75 else 'REVIEW_REQUIRED'

        return {
            'gate': 'voice_audit_pass_2',
            'overall_authenticity_score': authenticity,
            'threshold': 0.70,
            'status': status,
            'findings': [
                rhythm_analysis,
                clause_analysis,
                idea_analysis,
                opinion_analysis
            ],
            'baseline_comparison': baseline_rhythm,
            'recommendation': self._generate_recommendation(authenticity)
        }

    def _analyze_rhythm(self, sentences: List[str]) -> Dict:
        """Raw rhythm metrics for a set of sentences. Used to build baseline."""
        lengths = [self.processor.sentence_length_words(s) for s in sentences]
        if not lengths:
            return {}
        mean = self.calculator.mean(lengths)
        std_dev = self.calculator.standard_deviation(lengths)
        flatness_score = 1.0 - (std_dev / (mean + 1))
        return {
            'issue': 'rhythmic_flatness',
            'flatness_score': min(1.0, flatness_score),
            'threshold': 0.65,
            'mean_length': mean,
            'std_deviation': std_dev,
            'verdict': 'Good rhythm variation.' if flatness_score < 0.65 else 'Rhythmically flat.',
            'severity': 'none' if flatness_score < 0.65 else 'minor'
        }

    def _analyze_rhythm_vs_baseline(self, sentences: List[str], baseline: Dict = None) -> Dict:
        """
        Compare draft rhythm against the author's own reference baseline.
        If no baseline, falls back to generic threshold.
        """
        lengths = [self.processor.sentence_length_words(s) for s in sentences]
        if not lengths:
            return {}
        mean = self.calculator.mean(lengths)
        std_dev = self.calculator.standard_deviation(lengths)
        flatness_score = 1.0 - (std_dev / (mean + 1))

        if baseline and baseline.get('std_deviation'):
            baseline_std = baseline['std_deviation']
            # Flag if draft std_dev is more than 30% lower than the author's own rhythm
            relative_drop = (baseline_std - std_dev) / (baseline_std + 1)
            is_flat = relative_drop > 0.30
            threshold_label = f'reference std_dev={baseline_std:.1f}'
        else:
            is_flat = flatness_score >= 0.65
            threshold_label = '0.65 (default)'

        return {
            'issue': 'rhythmic_flatness',
            'flatness_score': min(1.0, flatness_score),
            'threshold': threshold_label,
            'mean_length': mean,
            'std_deviation': std_dev,
            'baseline_std_deviation': baseline.get('std_deviation') if baseline else None,
            'verdict': 'Rhythm matches reference writing.' if not is_flat else 'Flatter rhythm than your reference samples.',
            'severity': 'none' if not is_flat else 'minor'
        }

    def _analyze_clause_structure(self, sentences: List[str]) -> Dict:
        """
        Detect rigidity in clause positioning.
        Natural prose: varied clause positions. AI: rigid SVO pattern.
        """
        clause_patterns = []
        
        for sentence in sentences:
            patterns = self.processor.get_clause_structure(sentence)
            clause_patterns.append(patterns)
        
        # Measure consistency of clause order
        # Simple heuristic: count how many sentences start with subject
        sentences_lower = [s.lower() for s in sentences]
        
        # Common AI pattern: sentence starts with noun/subject
        typical_starters = ['the ', 'this ', 'it ', 'a ', 'an ', 'your ', 'their ']
        rigid_starters = sum(
            1 for s in sentences_lower 
            if any(s.startswith(starter) for starter in typical_starters)
        )
        
        rigid_percentage = (rigid_starters / len(sentences) * 100) if sentences else 0
        
        return {
            'issue': 'clause_structure_rigidity',
            'rigid_percentage': rigid_percentage,
            'threshold': 70,
            'verdict': 'Acceptable variation in clause positions.' if rigid_percentage < 70 else 'Rigid clause structure detected.',
            'severity': 'none' if rigid_percentage < 70 else 'minor'
        }

    def _analyze_idea_flow(self, sentences: List[str]) -> Dict:
        """
        Detect AI assembly patterns vs. natural thought flow.
        AI: lots of explicit transitions. Humans: more implicit flow.
        """
        # Explicit transition words
        transitions = [
            'furthermore', 'additionally', 'moreover', 'also', 'besides',
            'however', 'but', 'yet', 'still', 'nevertheless',
            'therefore', 'thus', 'hence', 'consequently', 'as a result'
        ]
        
        transition_count = 0
        for sentence in sentences:
            sentence_lower = sentence.lower()
            for trans in transitions:
                if trans in sentence_lower:
                    transition_count += 1
        
        # Rate: percentage of sentences with explicit transitions
        transition_rate = (transition_count / len(sentences) * 100) if sentences else 0
        
        # Natural: 15-25%, AI: 40%+
        
        return {
            'issue': 'idea_assembly_signals',
            'explicit_transitions': transition_count,
            'explicit_transition_rate': transition_rate / 100,
            'baseline_rate': 0.20,
            'delta': (transition_rate / 100) - 0.20,
            'verdict': 'Natural flow. Transition rate matches baseline.' if 15 < transition_rate < 35 else 'Transitions may be over/under-utilized.',
            'severity': 'none'
        }

    def _analyze_opinionated_framing(self, draft: str, sentences: List[str]) -> Dict:
        """Raw opinion metrics. Used to build baseline from reference samples."""
        strong_markers = [
            'must', 'will', 'always', 'never', 'crucial', 'essential',
            'wrong', 'right', 'best', 'worst', 'clearly', 'obviously'
        ]
        strong_count = sum(draft.lower().count(marker) for marker in strong_markers)
        total_sentences = len(sentences)
        strong_ratio = (strong_count / (total_sentences or 1)) * 100
        return {
            'issue': 'opinionated_framing',
            'strong_stance_ratio': strong_ratio / 100,
            'baseline_ratio': 0.68,
            'delta': (strong_ratio / 100) - 0.68,
            'verdict': 'Acceptable. Some caution is natural.' if strong_ratio > 30 else 'Strong opinionated framing.',
            'severity': 'minor' if strong_ratio < 40 else 'none'
        }

    def _analyze_opinionated_framing_vs_baseline(self, draft: str, sentences: List[str], baseline: Dict = None) -> Dict:
        """
        Compare draft opinion strength against the author's own reference baseline.
        If no baseline, falls back to generic threshold.
        """
        strong_markers = [
            'must', 'will', 'always', 'never', 'crucial', 'essential',
            'wrong', 'right', 'best', 'worst', 'clearly', 'obviously'
        ]
        strong_count = sum(draft.lower().count(marker) for marker in strong_markers)
        total_sentences = len(sentences)
        strong_ratio = (strong_count / (total_sentences or 1)) * 100

        if baseline and baseline.get('strong_stance_ratio') is not None:
            baseline_ratio = baseline['strong_stance_ratio'] * 100
        else:
            baseline_ratio = 68  # generic fallback (0.68 * 100)

        delta = (strong_ratio / 100) - (baseline_ratio / 100)
        # Flag if draft opinion density is less than half the author's own baseline
        is_weak = strong_ratio < (baseline_ratio * 0.50)

        return {
            'issue': 'opinionated_framing',
            'strong_stance_ratio': strong_ratio / 100,
            'baseline_ratio': baseline_ratio / 100,
            'delta': round(delta, 3),
            'verdict': (
                'Opinion strength matches reference writing.' if not is_weak
                else 'Weaker stance than your reference samples — may read as cautious or generic.'
            ),
            'severity': 'minor' if is_weak else 'none'
        }

    def _calculate_authenticity_score(self, *analyses) -> float:
        """
        Calculate overall authenticity (0-1 scale).
        Higher = more authentic (human-like).
        """
        scores = []
        
        for analysis in analyses:
            if isinstance(analysis, dict):
                # Extract severity to scoring
                severity = analysis.get('severity', 'none')
                
                if severity == 'none':
                    scores.append(1.0)
                elif severity == 'minor':
                    scores.append(0.85)
                elif severity == 'moderate':
                    scores.append(0.65)
                else:
                    scores.append(0.5)
        
        return self.calculator.mean(scores) if scores else 0.7

    def _generate_recommendation(self, authenticity: float) -> str:
        """Generate recommendation based on authenticity score."""
        if authenticity > 0.85:
            return "Excellent. Prose is naturally thought through with strong authenticity."
        elif authenticity > 0.75:
            return "Pass. Prose feels naturally thought through with good variation."
        elif authenticity > 0.65:
            return "Minor issues. Some rhythm or framing adjustments would strengthen authenticity."
        else:
            return "Significant authenticity concerns. Rewrite recommended with focus on natural rhythm and opinionated stance."