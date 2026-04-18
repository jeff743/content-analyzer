"""
Text Processing Utilities
Handles tokenization, sentence parsing, and basic NLP operations.
No external ML libraries—pure Python implementation.
"""

import re
from collections import Counter
from typing import List, Dict, Tuple


class TextProcessor:
    """Core text processing operations."""

    def __init__(self):
        # Sentence end markers (basic, non-ML approach)
        self.sentence_end_pattern = r'[.!?]+(?:\s|$)'
        self.word_pattern = r'\b\w+\b'
        
        # Common punctuation for structural analysis
        self.em_dash_pattern = r'—'
        self.ellipsis_pattern = r'\.{3,}'
        self.parenthetical_pattern = r'\([^)]*\)'

    def extract_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences with basic heuristics.
        Handles edge cases like abbreviations, quotations.
        """
        # Replace common abbreviations with placeholder to prevent false splits
        text = re.sub(r'Dr\.\s', 'Dr§ ', text)
        text = re.sub(r'Mr\.\s', 'Mr§ ', text)
        text = re.sub(r'Mrs\.\s', 'Mrs§ ', text)
        text = re.sub(r'Ms\.\s', 'Ms§ ', text)
        text = re.sub(r'Prof\.\s', 'Prof§ ', text)
        
        # Split on sentence-ending punctuation
        sentences = re.split(self.sentence_end_pattern, text)
        
        # Restore abbreviations and clean
        sentences = [
            s.replace('Dr§', 'Dr.').replace('Mr§', 'Mr.').replace('Mrs§', 'Mrs.')
              .replace('Ms§', 'Ms.').replace('Prof§', 'Prof.').strip()
            for s in sentences
        ]
        
        # Remove empty sentences
        return [s for s in sentences if len(s) > 0]

    def extract_words(self, text: str) -> List[str]:
        """Extract individual words (lowercase, no punctuation)."""
        words = re.findall(self.word_pattern, text.lower())
        return words

    def extract_tokens(self, text: str) -> List[str]:
        """Extract tokens preserving case (for stylistic analysis)."""
        # Split on whitespace and punctuation, but preserve structure
        tokens = re.split(r'[\s\n]+', text.strip())
        return [t for t in tokens if t]

    def sentence_length_words(self, sentence: str) -> int:
        """Calculate word count in a sentence."""
        return len(self.extract_words(sentence))

    def sentence_length_characters(self, sentence: str) -> int:
        """Calculate character count in a sentence (including spaces)."""
        return len(sentence)

    def extract_ngrams(self, text: str, n: int) -> List[str]:
        """Extract n-grams from text (bigrams, trigrams, etc.)."""
        words = self.extract_words(text)
        ngrams = []
        for i in range(len(words) - n + 1):
            ngram = ' '.join(words[i:i+n])
            ngrams.append(ngram)
        return ngrams

    def find_paragraph_boundaries(self, text: str) -> List[Tuple[int, int]]:
        """
        Find paragraph start/end positions.
        Paragraphs separated by 2+ newlines or explicit paragraph markers.
        """
        paragraphs = re.split(r'\n\s*\n', text)
        boundaries = []
        pos = 0
        
        for para in paragraphs:
            if para.strip():
                start = text.find(para, pos)
                end = start + len(para)
                boundaries.append((start, end))
                pos = end
        
        return boundaries

    def extract_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def count_punctuation(self, text: str, pattern: str) -> int:
        """Count occurrences of a punctuation pattern."""
        return len(re.findall(pattern, text))

    def find_pattern_sequences(self, sentences: List[str], pattern_checker) -> List[int]:
        """
        Find sequences of sentences matching a condition.
        Returns indices where sequences start.
        pattern_checker: function that takes sentence and returns True/False
        """
        sequences = []
        in_sequence = False
        sequence_start = 0
        
        for i, sentence in enumerate(sentences):
            if pattern_checker(sentence):
                if not in_sequence:
                    sequence_start = i
                    in_sequence = True
            else:
                if in_sequence:
                    sequences.append(sequence_start)
                    in_sequence = False
        
        if in_sequence:
            sequences.append(sequence_start)
        
        return sequences

    def extract_sentence_openings(self, sentences: List[str]) -> List[str]:
        """Extract first 5-7 words of each sentence."""
        openings = []
        for sentence in sentences:
            words = self.extract_words(sentence)
            opening = ' '.join(words[:6])  # First 6 words
            if opening:
                openings.append(opening.lower())
        return openings

    def get_clause_structure(self, sentence: str) -> Dict[str, int]:
        """
        Analyze clause structure of a sentence.
        Returns counts of different clause patterns.
        """
        # Simple pattern-based analysis (not full parse tree)
        clause_patterns = {
            'independent': 0,
            'subordinate': 0,
            'relative': 0,
            'participial': 0
        }
        
        # Look for subordinating conjunctions
        subordinators = ['because', 'since', 'although', 'though', 'if', 'unless', 
                        'while', 'when', 'after', 'before', 'until', 'that', 'which']
        
        # Look for relative pronouns
        relatives = ['who', 'whom', 'whose', 'which', 'that']
        
        # Look for participle forms (-ing, -ed after verb)
        words = self.extract_words(sentence)
        
        for word in words:
            if word in subordinators:
                clause_patterns['subordinate'] += 1
            if word in relatives:
                clause_patterns['relative'] += 1
            if word.endswith('ing'):
                clause_patterns['participial'] += 1
        
        return clause_patterns

    def extract_quoted_phrases(self, text: str) -> List[str]:
        """Extract text within quotation marks."""
        quoted = re.findall(r'"([^"]*)"', text)
        quoted.extend(re.findall(r"'([^']*)'", text))
        return quoted

    def word_frequency(self, text: str) -> Dict[str, int]:
        """Calculate word frequency distribution."""
        words = self.extract_words(text)
        return dict(Counter(words))


class MetricsCalculator:
    """Calculate statistical metrics on text."""

    @staticmethod
    def mean(values: List[float]) -> float:
        """Calculate arithmetic mean."""
        if not values:
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def standard_deviation(values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        
        mean = MetricsCalculator.mean(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5

    @staticmethod
    def variance(values: List[float]) -> float:
        """Calculate variance."""
        if len(values) < 2:
            return 0.0
        
        mean = MetricsCalculator.mean(values)
        return sum((x - mean) ** 2 for x in values) / len(values)

    @staticmethod
    def ratio(numerator: float, denominator: float) -> float:
        """Safe division with zero handling."""
        if denominator == 0:
            return 0.0
        return numerator / denominator

    @staticmethod
    def density(count: int, total: int) -> float:
        """Calculate density as percentage (0-1 scale)."""
        if total == 0:
            return 0.0
        return count / total

    @staticmethod
    def percentile(values: List[float], percentile: float) -> float:
        """Calculate percentile (0-100)."""
        if not values:
            return 0.0
        
        sorted_values = sorted(values)
        index = int(len(sorted_values) * (percentile / 100))
        return sorted_values[min(index, len(sorted_values) - 1)]

    @staticmethod
    def outlier_count(values: List[float], threshold: float = 2.0) -> int:
        """
        Count values that are outliers (>threshold standard deviations from mean).
        """
        if len(values) < 2:
            return 0
        
        mean = MetricsCalculator.mean(values)
        std_dev = MetricsCalculator.standard_deviation(values)
        
        if std_dev == 0:
            return 0
        
        count = 0
        for value in values:
            if abs(value - mean) > threshold * std_dev:
                count += 1
        
        return count


class PhraseDatabase:
    """Database of known AI-generated and template phrases."""

    GENERIC_PHRASES = {
        'In today\'s fast-paced world': 'generic_intro',
        'It\'s more important than ever': 'generic_claim',
        'With the rise of': 'generic_trend',
        'Moving on to': 'template_transition',
        'As mentioned above': 'template_reference',
        'Another key point': 'template_transition',
        'The bottom line is': 'template_conclusion',
        'In conclusion': 'template_conclusion',
        'To summarize': 'template_conclusion',
        'It\'s worth noting that': 'hedging_qualifier',
        'One could argue that': 'hedging_qualifier',
        'Some might say': 'hedging_qualifier',
        'It could be argued': 'hedging_qualifier',
        'In today\'s world': 'generic_intro',
        'It is worth noting': 'hedging_qualifier',
        'Let me be clear': 'filler_opening',
        'To be honest': 'filler_opening',
        'It\'s important to understand': 'filler_opening',
        'The fact of the matter is': 'filler_opening'
    }

    HEDGING_TOKENS = {
        'perhaps', 'it seems', 'could be said', 'arguably',
        'one might', 'seems to', 'may', 'might', 'appears',
        'tends to', 'tend to', 'could be', 'might be',
        'worth noting', 'it should be noted', 'one could argue',
        'could be argued', 'to some extent', 'in many cases',
        'in some cases', 'for the most part', 'generally speaking',
        'broadly speaking', 'in a sense', 'more or less',
        'it\'s fair to say', 'it\'s safe to say', 'in many ways'
    }

    FILLER_OPENINGS = {
        'In today\'s world', 'In today\'s fast-paced', 'In today\'s digital',
        'It is worth noting', 'It\'s worth noting',
        'It is important to', 'It\'s important to',
        'Let me be clear', 'To be honest',
        'It\'s important to understand', 'It is important to understand',
        'The bottom line', 'It could be argued', 'Some might say',
        'One could argue', 'In conclusion', 'To summarize',
        'As mentioned above', 'Additionally', 'Moreover', 'Furthermore',
        'Finally', 'Lastly', 'First and foremost', 'Last but not least',
        'The takeaway here', 'The key takeaway', 'It\'s clear that',
        'It is clear that', 'Needless to say', 'Here\'s the thing',
        'Here\'s what', 'Here\'s how'
    }

    EM_DASH_OVERUSE_PHRASES = [
        # These are examples where em-dashes are used excessively
        # Pattern: clause — continuing thought — another clause
    ]

    @classmethod
    def find_generic_phrases(cls, text: str) -> List[Dict]:
        """
        Find generic/template phrases in text.
        Returns list of matches with location info.
        """
        matches = []
        text_lower = text.lower()
        
        for phrase, category in cls.GENERIC_PHRASES.items():
            # Simple substring search (can be improved with fuzzy matching)
            start = 0
            while True:
                pos = text_lower.find(phrase.lower(), start)
                if pos == -1:
                    break
                
                matches.append({
                    'phrase': phrase,
                    'category': category,
                    'position': pos,
                    'length': len(phrase)
                })
                
                start = pos + 1
        
        return sorted(matches, key=lambda x: x['position'])

    @classmethod
    def find_hedging_tokens(cls, sentence: str) -> List[str]:
        """Find hedging tokens in a sentence."""
        words = sentence.lower().split()
        found = []
        
        for token in cls.HEDGING_TOKENS:
            if token in sentence.lower():
                found.append(token)
        
        return found

    @classmethod
    def find_filler_openings(cls, sentence: str) -> bool:
        """Check if sentence starts with a filler opening."""
        sentence_lower = sentence.lower().strip()
        
        for opening in cls.FILLER_OPENINGS:
            if sentence_lower.startswith(opening.lower()):
                return True
        
        return False
