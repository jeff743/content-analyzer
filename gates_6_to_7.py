"""
Gates 6-7: Punctuation Forensics and Viewer-First Filter
"""

from typing import List, Dict
from text_processor import TextProcessor, MetricsCalculator, PhraseDatabase


class PunctuationForensics:
    """
    Gate 6: Punctuation Forensics
    Detects structural AI tells hidden in punctuation patterns.
    """

    def __init__(self):
        self.processor = TextProcessor()
        self.calculator = MetricsCalculator()

    def analyze(self, draft: str) -> Dict:
        """
        Analyze punctuation patterns for AI hallmarks.
        """
        sentences = self.processor.extract_sentences(draft)
        total_words = len(self.processor.extract_words(draft))
        
        # Individual pattern analyses
        em_dash_analysis = self._analyze_em_dashes(draft, total_words)
        staccato_analysis = self._analyze_staccato(sentences, total_words)
        hedging_analysis = self._analyze_hedging_density(sentences)
        filler_analysis = self._analyze_filler_openings(sentences, total_words)
        parenthetical_analysis = self._analyze_parentheticals(draft, total_words)
        ellipsis_analysis = self._analyze_ellipsis(draft, total_words)
        colon_analysis = self._analyze_colons(draft, total_words)

        # Count violations
        analyses = [
            em_dash_analysis,
            staccato_analysis,
            hedging_analysis,
            filler_analysis,
            parenthetical_analysis,
            ellipsis_analysis,
            colon_analysis,
        ]
        
        violations = sum(1 for a in analyses if a.get('severity') in ['minor', 'major'])
        threshold = 2
        
        status = 'PASS' if violations <= threshold else 'WARNING'
        
        return {
            'gate': 'punctuation_forensics',
            'overall_verdict': status,
            'threshold_score': threshold,
            'violations': violations,
            'punctuation_analysis': analyses,
            'recommendation': self._generate_recommendation(violations, threshold)
        }

    def _analyze_em_dashes(self, text: str, total_words: int) -> Dict:
        """Em-dashes: natural copywriting uses sparingly; flag above 4 per 1000."""
        em_dash_count = self.processor.count_punctuation(text, r'—')
        per_1000 = (em_dash_count / total_words * 1000) if total_words > 0 else 0

        severity = 'none'
        verdict = 'PASS - Within acceptable range'

        if per_1000 > 6:
            severity = 'major'
            verdict = 'FAIL - Excessive em-dash usage (AI pattern)'
        elif per_1000 > 4:
            severity = 'minor'
            verdict = 'WARNING - Slightly elevated em-dash usage'

        return {
            'pattern': 'em_dash_frequency',
            'count': em_dash_count,
            'per_1000_words': per_1000,
            'baseline_low': 1,
            'baseline_high': 3,
            'flag_threshold': 4,
            'verdict': verdict,
            'severity': severity
        }

    def _analyze_staccato(self, sentences: List[str], total_words: int) -> Dict:
        """Staccato: 3+ short sentences in a row is AI pattern."""
        short_sentence_threshold = 10  # Words
        
        # Find staccato sequences (3+ short sentences consecutive)
        sequences = []
        sequence_start = None
        sequence_count = 0
        
        for i, sentence in enumerate(sentences):
            word_count = self.processor.sentence_length_words(sentence)
            
            if word_count < short_sentence_threshold:
                if sequence_count == 0:
                    sequence_start = i
                sequence_count += 1
            else:
                if sequence_count >= 3:
                    sequences.append((sequence_start, sequence_count))
                sequence_count = 0
        
        if sequence_count >= 3:
            sequences.append((sequence_start, sequence_count))
        
        per_1000 = (len(sequences) / total_words * 1000) if total_words > 0 else 0
        
        severity = 'none'
        verdict = 'PASS - Normal rhythm'
        
        if per_1000 > 2:
            severity = 'major'
            verdict = 'FAIL - Multiple staccato sequences (AI pattern)'
        elif per_1000 > 1.5:
            severity = 'minor'
            verdict = 'WARNING - Slightly elevated staccato patterns'
        elif len(sequences) > 0:
            severity = 'minor'
            verdict = 'WARNING - Slightly elevated but acceptable'
        
        return {
            'pattern': 'staccato_sequences',
            'sequences_found': len(sequences),
            'per_1000_words': per_1000,
            'baseline': 0.5,
            'flag_threshold': 2,
            'verdict': verdict,
            'severity': severity
        }

    def _analyze_hedging_density(self, sentences: List[str]) -> Dict:
        """Hedging: AI 25-35%, humans 5-10%."""
        phrase_db = PhraseDatabase()
        hedging_sentences = 0
        
        for sentence in sentences:
            tokens = phrase_db.find_hedging_tokens(sentence)
            if tokens:
                hedging_sentences += 1
        
        percentage = (hedging_sentences / len(sentences) * 100) if sentences else 0
        
        severity = 'none'
        verdict = 'PASS - Normal opinionated expression'
        
        if percentage > 30:
            severity = 'major'
            verdict = 'FAIL - Excessive hedging (AI pattern)'
        elif percentage > 20:
            severity = 'minor'
            verdict = 'WARNING - Above-normal hedging frequency'
        
        return {
            'pattern': 'hedging_density',
            'hedging_sentences': hedging_sentences,
            'percentage': percentage,
            'flag_threshold': 20,
            'verdict': verdict,
            'severity': severity
        }

    def _analyze_filler_openings(self, sentences: List[str], total_words: int) -> Dict:
        """Filler openings: AI 5-8 per 1000, humans near 0."""
        phrase_db = PhraseDatabase()
        filler_count = sum(
            1 for s in sentences 
            if phrase_db.find_filler_openings(s)
        )
        
        per_1000 = (filler_count / total_words * 1000) if total_words > 0 else 0
        
        severity = 'none'
        verdict = 'PASS - Minimal filler'
        
        if filler_count > 5:
            severity = 'major'
            verdict = 'FAIL - Excessive filler openings (AI pattern)'
        elif filler_count > 3:
            severity = 'minor'
            verdict = 'WARNING - Above-normal filler openings'
        
        return {
            'pattern': 'filler_openings',
            'count': filler_count,
            'per_1000_words': per_1000,
            'flag_threshold': 3,
            'verdict': verdict,
            'severity': severity
        }

    def _analyze_parentheticals(self, text: str, total_words: int) -> Dict:
        """Parenthetical overuse: humans minimal, AI uses for artificial personality."""
        parens_count = self.processor.count_punctuation(text, r'\([^)]*\)')
        em_dash_inserts = self.processor.count_punctuation(text, r'—[^—]*—')
        
        total = parens_count + em_dash_inserts
        per_1000 = (total / total_words * 1000) if total_words > 0 else 0
        
        severity = 'none'
        verdict = 'PASS - Natural usage'
        
        if per_1000 > 6:
            severity = 'major'
            verdict = 'FAIL - Excessive parenthetical insertions'
        elif per_1000 > 4:
            severity = 'minor'
            verdict = 'WARNING - Above-normal parenthetical usage'
        
        return {
            'pattern': 'parenthetical_overuse',
            'count': total,
            'per_1000_words': per_1000,
            'flag_threshold': 4,
            'verdict': verdict,
            'severity': severity
        }

    def _analyze_ellipsis(self, text: str, total_words: int) -> Dict:
        """Ellipsis: AI 2-4 per 1000, humans near 0."""
        ellipsis_count = self.processor.count_punctuation(text, r'\.{3,}')
        per_1000 = (ellipsis_count / total_words * 1000) if total_words > 0 else 0
        
        severity = 'none'
        verdict = 'PASS - No artificial ellipses'
        
        if ellipsis_count > 3:
            severity = 'major'
            verdict = 'FAIL - Excessive ellipses (artificial contemplation)'
        elif ellipsis_count > 1:
            severity = 'minor'
            verdict = 'WARNING - Above-normal ellipsis usage'
        elif ellipsis_count == 1:
            severity = 'none'
            verdict = 'PASS - Acceptable occasional ellipsis'
        
        return {
            'pattern': 'ellipsis_usage',
            'count': ellipsis_count,
            'per_1000_words': per_1000,
            'flag_threshold': 1,
            'verdict': verdict,
            'severity': severity
        }

    def _analyze_colons(self, text: str, total_words: int) -> Dict:
        """Colons: unnatural in copywriting except before bullet lists."""
        import re
        # Find all colons not followed by a newline+bullet pattern
        all_colons = len(re.findall(r':', text))
        # Colons that introduce bullet lists (colon followed by newline and bullet/dash/number)
        list_colons = len(re.findall(r':\s*\n\s*[-*•\d]', text))
        # Standalone colons (not list introductions) are the concern
        standalone_colons = all_colons - list_colons
        per_1000 = (standalone_colons / total_words * 1000) if total_words > 0 else 0

        severity = 'none'
        verdict = 'PASS - No non-list colons detected'

        if standalone_colons >= 3:
            severity = 'major'
            verdict = 'FAIL - Colons used outside bullet lists (unnatural in copywriting)'
        elif standalone_colons >= 1:
            severity = 'minor'
            verdict = f'WARNING - {standalone_colons} colon(s) used outside bullet lists'

        return {
            'pattern': 'colon_usage',
            'count': standalone_colons,
            'list_colons': list_colons,
            'per_1000_words': per_1000,
            'flag_threshold': 1,
            'verdict': verdict,
            'severity': severity,
        }

    def _generate_recommendation(self, violations: int, threshold: int) -> str:
        """Generate recommendation."""
        if violations == 0:
            return "Pass. Punctuation patterns are natural and human-like."
        elif violations <= threshold:
            return "Pass. Minor punctuation patterns present but within acceptable range."
        else:
            return "Review recommended. Multiple punctuation patterns detected that suggest AI generation."


class ViewerFirstFilter:
    """
    Gate 7: Viewer-First Filter
    Ensures every line serves the reader, not the writer's ego.
    """

    def __init__(self):
        self.processor = TextProcessor()
        self.calculator = MetricsCalculator()

    def analyze(self, draft: str) -> Dict:
        """
        Evaluate if content is reader-centric vs. self-serving.
        """
        sentences = self.processor.extract_sentences(draft)
        
        # Self-reference audit
        self_ref = self._audit_self_reference(draft, sentences)
        
        # Reader-centric language
        reader_lang = self._audit_reader_language(draft, sentences)
        
        # Benefit vs. narrative ratio
        benefit_ratio = self._analyze_benefit_narrative_ratio(draft)
        
        # Calculate overall reader-centricity
        reader_centricity = self._calculate_reader_centricity(self_ref, reader_lang, benefit_ratio)
        
        status = 'PASS' if reader_centricity > 0.75 else 'REVIEW_REQUIRED'
        
        return {
            'gate': 'viewer_first_filter',
            'overall_verdict': status,
            'reader_centricity_score': reader_centricity,
            'threshold': 0.75,
            'findings': [
                self_ref,
                reader_lang,
                benefit_ratio
            ],
            'recommendation': self._generate_recommendation(reader_centricity)
        }

    def _audit_self_reference(self, draft: str, sentences: List[str]) -> Dict:
        """
        Measure self-referential language density.
        """
        self_ref_markers = ['i ', 'i\'', 'my ', 'me ', 'myself']
        
        self_ref_count = sum(
            draft.lower().count(marker) 
            for marker in self_ref_markers
        )
        
        total_words = len(self.processor.extract_words(draft))
        percentage = (self_ref_count / total_words * 100) if total_words > 0 else 0
        
        threshold = 15  # Max acceptable
        verdict = 'PASS - Appropriately balanced' if percentage < threshold else 'HIGH - Excessive self-focus'
        severity = 'none' if percentage < threshold else 'major'
        
        return {
            'issue': 'self_reference_density',
            'percentage': percentage,
            'threshold': threshold,
            'verdict': verdict,
            'severity': severity
        }

    def _audit_reader_language(self, draft: str, sentences: List[str]) -> Dict:
        """
        Measure reader-centric language (you, your, reader, this means for you).
        """
        reader_markers = [
            'you\'ll', 'you ', 'your ', 'the reader', 'this means for you',
            'here\'s how', 'you can', 'you will', 'apply this', 'use this'
        ]
        
        reader_count = sum(
            draft.lower().count(marker) 
            for marker in reader_markers
        )
        
        total_instruction_sentences = len([
            s for s in sentences 
            if any(marker in s.lower() for marker in ['you', 'your', 'reader', 'action', 'step'])
        ])
        
        ratio = (reader_count / max(total_instruction_sentences, 1)) if total_instruction_sentences > 0 else 0
        
        threshold = 0.70
        verdict = 'STRONG - Content is reader-focused' if ratio > threshold else 'WEAK - More reader focus needed'
        severity = 'none' if ratio > threshold else 'minor'
        
        return {
            'issue': 'reader_centric_language_ratio',
            'ratio': min(1.0, ratio),
            'threshold': threshold,
            'verdict': verdict,
            'severity': severity
        }

    def _analyze_benefit_narrative_ratio(self, draft: str) -> Dict:
        """
        Measure percentage of space devoted to writer narrative vs. reader benefit.
        """
        sentences = self.processor.extract_sentences(draft)
        
        writer_narrative_markers = [
            'i ', 'i\'', 'my ', 'me ', 'my journey', 'i discovered',
            'i built', 'i created', 'i found', 'spent months'
        ]
        
        benefit_markers = [
            'you ', 'your ', 'benefit', 'value', 'advantage', 'help',
            'solution', 'result', 'outcome', 'here\'s'
        ]
        
        narrative_sentences = sum(
            1 for s in sentences 
            if any(marker in s.lower() for marker in writer_narrative_markers)
        )
        
        benefit_sentences = sum(
            1 for s in sentences 
            if any(marker in s.lower() for marker in benefit_markers)
        )
        
        writer_percentage = (narrative_sentences / len(sentences) * 100) if sentences else 0
        
        threshold = 30
        verdict = 'PASS - Balanced narrative and benefit' if writer_percentage < threshold else 'HIGH - Too much writer narrative'
        severity = 'none' if writer_percentage < threshold else 'minor'
        
        return {
            'issue': 'benefit_narrative_ratio',
            'writer_narrative_percentage': writer_percentage,
            'benefit_sentences': benefit_sentences,
            'threshold': threshold,
            'verdict': verdict,
            'severity': severity
        }

    def _calculate_reader_centricity(self, self_ref: Dict, reader_lang: Dict, benefit: Dict) -> float:
        """
        Calculate overall reader-centricity score (0-1).
        """
        scores = []
        
        # Self-ref: lower % = better (invert score)
        self_ref_score = max(0.0, 1.0 - (self_ref['percentage'] / 20))
        scores.append(self_ref_score)
        
        # Reader language: higher ratio = better
        scores.append(reader_lang['ratio'])
        
        # Benefit ratio: lower writer % = better (invert)
        benefit_score = max(0.0, 1.0 - (benefit['writer_narrative_percentage'] / 50))
        scores.append(benefit_score)
        
        return self.calculator.mean(scores)

    def _generate_recommendation(self, score: float) -> str:
        """Generate recommendation based on reader-centricity."""
        if score > 0.85:
            return "Excellent. Content is consistently reader-focused."
        elif score > 0.75:
            return "Pass. Content is consistently reader-focused with appropriate use of writer authority."
        elif score > 0.65:
            return "Minor adjustments recommended. Increase focus on reader application of concepts."
        else:
            return "Significant rewrite recommended. Content should be reframed from reader perspective rather than writer narrative."