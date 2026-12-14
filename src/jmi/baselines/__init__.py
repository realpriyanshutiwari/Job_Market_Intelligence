"""RULE-BASED BASELINES. Never used by the application.

They exist so every neural component can be compared against a simple, transparent alternative in the evaluation
reports ("the neural model beats the rule baseline by X points"). Rule knowledge used to make weak TRAINING labels
also lives with the baselines' sources:
  * jmi.skills.dictionary          regex dictionary skill extractor   (baseline + weak NER labels)
  * jmi.cleaning.roles             regex title -> role / seniority     (baseline + weak title labels)
  * jmi.skills.inference.implied_skills, config/skill_implications.yaml (baseline + calibration labels)
  * jmi.baselines.normalization    exact / character n-gram skill normalization
"""
