"""
Run this once to pre-train and save the model before starting the API.
Usage: python backend/train.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from model import train
train()
