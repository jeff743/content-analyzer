#!/usr/bin/env python3
"""
AI Content Quality Pipeline - Main Orchestrator
Coordinates all seven gates and produces comprehensive analysis reports.

Usage:
    python main.py analyze --draft draft.txt --references reference_samples/
    python main.py score --draft draft.txt --threshold 25
    python main.py pipeline --draft draft.txt --references reference_samples/ --output report.json
"""

import json
import sys
import os
from pathlib import Path
from typing import List, Dict
from datetime import datetime

# Import gate implementations
from text_processor import TextProcessor
from gates_1_to_3 import VoiceFingerprintAnalyzer, ScoringEngine, BrandProtectionFilter
from gates_4_to_5 import VoiceAuditPass1, VoiceAuditPass2
from gates_6_to_7 import PunctuationForensics, ViewerFirstFilter


class ContentQualityPipeline:
    """
    Main pipeline orchestrator. Processes a draft through all seven gates.
    """

    def __init__(self):
        self.processor = TextProcessor()
        self.voice_fingerprint = VoiceFingerprintAnalyzer()
        self.scoring_engine = ScoringEngine(threshold=25)
        self.brand_protection = BrandProtectionFilter()
        self.voice_audit_pass1 = VoiceAuditPass1()
        self.voice_audit_pass2 = VoiceAuditPass2()
        self.punctuation = PunctuationForensics()
        self.viewer_first = ViewerFirstFilter()

    def run_full_pipeline(self, draft_text: str, reference_samples: List[str] = None) -> Dict:
        """
        Execute all seven gates and return comprehensive report.
        """
        report = {
            'metadata': {
                'analysis_timestamp': datetime.utcnow().isoformat(),
                'word_count': len(self.processor.extract_words(draft_text)),
                'sentence_count': len(self.processor.extract_sentences(draft_text)),
                'reference_samples_used': len(reference_samples) if reference_samples else 0
            },
            'gates': {},
            'summary': {}
        }

        print("🔄 Running Content Quality Pipeline...")
        print(f"   Draft word count: {report['metadata']['word_count']}")
        print(f"   Reference samples: {report['metadata']['reference_samples_used']}")
        print()

        # Gate 1: Voice Fingerprint
        print("Gate 1: Voice Fingerprint Analysis...")
        try:
            baseline_fingerprint = None
            if reference_samples:
                baseline_fingerprint = self.voice_fingerprint.analyze_reference_samples(reference_samples)
                report['gates']['gate_1_voice_fingerprint'] = baseline_fingerprint
                print("   ✓ Fingerprint established from reference samples")
            else:
                print("   ⚠ No reference samples provided (skipping fingerprint baseline)")
        except Exception as e:
            print(f"   ✗ Error in Gate 1: {str(e)}")
            report['gates']['gate_1_voice_fingerprint'] = {'error': str(e)}

        # Gate 2: Scoring Engine
        print("Gate 2: Scoring Engine (AI Detection)...")
        try:
            score_result = self.scoring_engine.score_draft(draft_text)
            report['gates']['gate_2_scoring_engine'] = score_result
            print(f"   Score: {score_result['score']}/100 (Threshold: {score_result['threshold']})")
            print(f"   Status: {score_result['status']}")
        except Exception as e:
            print(f"   ✗ Error in Gate 2: {str(e)}")
            report['gates']['gate_2_scoring_engine'] = {'error': str(e)}

        # Gate 3: Brand Protection
        print("Gate 3: Brand Protection Filter...")
        try:
            brand_result = self.brand_protection.evaluate_content(draft_text)
            report['gates']['gate_3_brand_protection'] = brand_result
            print(f"   Score: {brand_result['total_score']}/5")
            print(f"   Status: {brand_result['status']}")
        except Exception as e:
            print(f"   ✗ Error in Gate 3: {str(e)}")
            report['gates']['gate_3_brand_protection'] = {'error': str(e)}

        # Gate 4: Voice Audit Pass 1
        print("Gate 4: Voice Audit - Pass 1 (Generic Phrases)...")
        try:
            audit1_result = self.voice_audit_pass1.analyze(draft_text, reference_samples)
            report['gates']['gate_4_voice_audit_pass1'] = audit1_result
            print(f"   Generic phrases found: {audit1_result['generic_phrases_found']}")
            print(f"   Status: {audit1_result['status']}")
        except Exception as e:
            print(f"   ✗ Error in Gate 4: {str(e)}")
            report['gates']['gate_4_voice_audit_pass1'] = {'error': str(e)}

        # Gate 5: Voice Audit Pass 2
        print("Gate 5: Voice Audit - Pass 2 (Rhythmic Analysis)...")
        try:
            audit2_result = self.voice_audit_pass2.analyze(draft_text, reference_samples)
            report['gates']['gate_5_voice_audit_pass2'] = audit2_result
            print(f"   Authenticity score: {audit2_result['overall_authenticity_score']:.2f}")
            print(f"   Status: {audit2_result['status']}")
        except Exception as e:
            print(f"   ✗ Error in Gate 5: {str(e)}")
            report['gates']['gate_5_voice_audit_pass2'] = {'error': str(e)}

        # Gate 6: Punctuation Forensics
        print("Gate 6: Punctuation Forensics...")
        try:
            punct_result = self.punctuation.analyze(draft_text)
            report['gates']['gate_6_punctuation_forensics'] = punct_result
            print(f"   Punctuation violations: {punct_result['violations']}")
            print(f"   Status: {punct_result['overall_verdict']}")
        except Exception as e:
            print(f"   ✗ Error in Gate 6: {str(e)}")
            report['gates']['gate_6_punctuation_forensics'] = {'error': str(e)}

        # Gate 7: Viewer-First Filter
        print("Gate 7: Viewer-First Filter...")
        try:
            viewer_result = self.viewer_first.analyze(draft_text)
            report['gates']['gate_7_viewer_first'] = viewer_result
            print(f"   Reader-centricity score: {viewer_result['reader_centricity_score']:.2f}")
            print(f"   Status: {viewer_result['overall_verdict']}")
        except Exception as e:
            print(f"   ✗ Error in Gate 7: {str(e)}")
            report['gates']['gate_7_viewer_first'] = {'error': str(e)}

        print()
        
        # Generate summary
        report['summary'] = self._generate_summary(report['gates'])
        
        return report

    def _generate_summary(self, gates: Dict) -> Dict:
        """
        Synthesize gate results into actionable summary and final verdict.
        """
        summary = {
            'final_verdict': 'PENDING',
            'critical_issues': [],
            'recommendations': [],
            'passing_gates': 0,
            'total_gates': 7
        }

        issue_count = 0

        # Analyze Gate 2 (Scoring)
        if 'gate_2_scoring_engine' in gates and 'error' not in gates['gate_2_scoring_engine']:
            score_gate = gates['gate_2_scoring_engine']
            summary['passing_gates'] += 1 if score_gate['status'] == 'PASS' else 0
            
            if score_gate['status'] != 'PASS':
                issue_count += 1
                summary['critical_issues'].append(f"Scoring engine above threshold ({score_gate['score']}/{score_gate['threshold']})")
                for issue in score_gate['primary_issues'][:2]:
                    summary['recommendations'].append(f"Fix: {issue}")

        # Analyze Gate 3 (Brand Protection)
        if 'gate_3_brand_protection' in gates and 'error' not in gates['gate_3_brand_protection']:
            brand_gate = gates['gate_3_brand_protection']
            summary['passing_gates'] += 1 if brand_gate['status'] == 'PASS' else 0
            
            if brand_gate['status'] != 'PASS':
                issue_count += 1
                summary['critical_issues'].append(f"Brand protection: {brand_gate['total_score']}/5 questions passed")

        # Analyze Gate 4 (Voice Audit Pass 1)
        if 'gate_4_voice_audit_pass1' in gates and 'error' not in gates['gate_4_voice_audit_pass1']:
            audit1_gate = gates['gate_4_voice_audit_pass1']
            summary['passing_gates'] += 1 if audit1_gate['status'] == 'PASS' else 0
            
            if audit1_gate['status'] != 'PASS':
                issue_count += 1
                phrases = audit1_gate.get('generic_phrases_found', 0)
                summary['critical_issues'].append(f"Voice audit pass 1 detected {phrases} generic phrases")

        # Analyze Gate 5 (Voice Audit Pass 2)
        if 'gate_5_voice_audit_pass2' in gates and 'error' not in gates['gate_5_voice_audit_pass2']:
            audit2_gate = gates['gate_5_voice_audit_pass2']
            summary['passing_gates'] += 1 if audit2_gate['status'].startswith('PASS') else 0
            
            if not audit2_gate['status'].startswith('PASS'):
                issue_count += 1

        # Analyze Gate 6 (Punctuation)
        if 'gate_6_punctuation_forensics' in gates and 'error' not in gates['gate_6_punctuation_forensics']:
            punct_gate = gates['gate_6_punctuation_forensics']
            summary['passing_gates'] += 1 if punct_gate['overall_verdict'] == 'PASS' else 0
            
            if punct_gate['overall_verdict'] != 'PASS':
                issue_count += 1

        # Analyze Gate 7 (Viewer First)
        if 'gate_7_viewer_first' in gates and 'error' not in gates['gate_7_viewer_first']:
            viewer_gate = gates['gate_7_viewer_first']
            summary['passing_gates'] += 1 if viewer_gate['overall_verdict'] == 'PASS' else 0
            
            if viewer_gate['overall_verdict'] != 'PASS':
                issue_count += 1
                summary['recommendations'].append("Increase reader-centric framing and reduce self-reference")

        # Determine final verdict
        if summary['passing_gates'] == 7:
            summary['final_verdict'] = 'APPROVED'
            summary['recommendation_summary'] = "✓ Content passes all quality gates. Ready to publish."
        elif summary['passing_gates'] >= 5:
            summary['final_verdict'] = 'MINOR_REVISIONS_RECOMMENDED'
            summary['recommendation_summary'] = f"⚠ {issue_count} gate(s) require attention. Address the issues above."
        else:
            summary['final_verdict'] = 'REWRITE_RECOMMENDED'
            summary['recommendation_summary'] = f"✗ {issue_count}+ critical issues detected. Significant rewriting recommended."

        return summary


class CLI:
    """Command-line interface."""

    def __init__(self):
        self.pipeline = ContentQualityPipeline()

    def load_file(self, path: str) -> str:
        """Load text from file."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"✗ File not found: {path}")
            sys.exit(1)
        except Exception as e:
            print(f"✗ Error reading file: {str(e)}")
            sys.exit(1)

    def load_reference_samples(self, directory: str) -> List[str]:
        """Load all text files from a directory."""
        samples = []
        
        try:
            path = Path(directory)
            
            if not path.exists():
                print(f"⚠ Reference directory not found: {directory}")
                return samples
            
            for file_path in path.glob('*.txt'):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        samples.append(f.read())
                except Exception as e:
                    print(f"⚠ Error reading {file_path}: {str(e)}")
            
            print(f"   Loaded {len(samples)} reference sample(s)")
            return samples
        
        except Exception as e:
            print(f"⚠ Error loading reference samples: {str(e)}")
            return samples

    def save_report(self, report: Dict, output_path: str):
        """Save report to JSON file."""
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2)
            print(f"\n✓ Report saved to: {output_path}")
        except Exception as e:
            print(f"✗ Error saving report: {str(e)}")
            sys.exit(1)

    def run_analyze(self, draft_path: str, ref_dir: str = None):
        """Run full pipeline analysis."""
        print("=" * 60)
        print("AI CONTENT QUALITY PIPELINE")
        print("=" * 60)
        print()

        # Load draft
        print(f"Loading draft: {draft_path}")
        draft = self.load_file(draft_path)
        print(f"   ✓ Loaded {len(draft.split())} words")
        print()

        # Load reference samples
        print(f"Loading reference samples from: {ref_dir or 'none provided'}")
        references = []
        if ref_dir:
            references = self.load_reference_samples(ref_dir)
        print()

        # Run pipeline
        report = self.pipeline.run_full_pipeline(draft, references if references else None)

        # Print summary
        print("=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)
        print()
        print(f"Final Verdict: {report['summary']['final_verdict']}")
        print(f"Passing Gates: {report['summary']['passing_gates']}/7")
        print()
        print(report['summary']['recommendation_summary'])
        print()

        if report['summary']['critical_issues']:
            print("Critical Issues:")
            for issue in report['summary']['critical_issues']:
                print(f"  • {issue}")
            print()

        if report['summary']['recommendations']:
            print("Recommendations:")
            for rec in report['summary']['recommendations'][:5]:
                print(f"  • {rec}")
            print()

        return report

    def run_score_only(self, draft_path: str, threshold: int = 25):
        """Run only the scoring engine."""
        print("=" * 60)
        print("SCORING ENGINE ANALYSIS")
        print("=" * 60)
        print()

        draft = self.load_file(draft_path)
        print(f"Analyzing: {draft_path} ({len(draft.split())} words)")
        print()

        scorer = ScoringEngine(threshold=threshold)
        result = scorer.score_draft(draft)

        print(f"Score: {result['score']}/100")
        print(f"Threshold: {result['threshold']}")
        print(f"Status: {result['status']}")
        print()
        print("Component Breakdown:")
        for component, score in result['component_scores'].items():
            print(f"  {component}: {score}")
        print()

        if result['primary_issues']:
            print("Primary Issues:")
            for issue in result['primary_issues']:
                print(f"  • {issue}")

        return result


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python main.py analyze --draft draft.txt --references ref_dir/")
        print("  python main.py score --draft draft.txt")
        print("  python main.py pipeline --draft draft.txt --references ref_dir/ --output report.json")
        sys.exit(1)

    command = sys.argv[1]
    cli = CLI()

    if command == 'analyze':
        # Full analysis with human-readable output
        draft_path = None
        ref_dir = None

        for i, arg in enumerate(sys.argv[2:]):
            if arg == '--draft' and i + 2 < len(sys.argv):
                draft_path = sys.argv[i + 3]
            elif arg == '--references' and i + 2 < len(sys.argv):
                ref_dir = sys.argv[i + 3]

        if not draft_path:
            print("Error: --draft parameter required")
            sys.exit(1)

        report = cli.run_analyze(draft_path, ref_dir)

        # Save JSON report to output directory
        output_file = 'output/analysis_report.json'
        cli.save_report(report, output_file)

    elif command == 'score':
        # Scoring engine only
        draft_path = None
        threshold = 25

        for i, arg in enumerate(sys.argv[2:]):
            if arg == '--draft' and i + 2 < len(sys.argv):
                draft_path = sys.argv[i + 3]
            elif arg == '--threshold' and i + 2 < len(sys.argv):
                threshold = int(sys.argv[i + 3])

        if not draft_path:
            print("Error: --draft parameter required")
            sys.exit(1)

        result = cli.run_score_only(draft_path, threshold)

    elif command == 'pipeline':
        # Full pipeline with JSON output
        draft_path = None
        ref_dir = None
        output_path = 'output/pipeline_report.json'

        for i, arg in enumerate(sys.argv[2:]):
            if arg == '--draft' and i + 2 < len(sys.argv):
                draft_path = sys.argv[i + 3]
            elif arg == '--references' and i + 2 < len(sys.argv):
                ref_dir = sys.argv[i + 3]
            elif arg == '--output' and i + 2 < len(sys.argv):
                output_path = sys.argv[i + 3]

        if not draft_path:
            print("Error: --draft parameter required")
            sys.exit(1)

        draft = cli.load_file(draft_path)
        references = []
        if ref_dir:
            references = cli.load_reference_samples(ref_dir)

        report = cli.pipeline.run_full_pipeline(draft, references if references else None)

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        cli.save_report(report, output_path)

        print(f"\nFinal Verdict: {report['summary']['final_verdict']}")
        print(f"Passing Gates: {report['summary']['passing_gates']}/7")

    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == '__main__':
    main()