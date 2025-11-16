#!/usr/bin/env python
"""Analyze the emergent language learned by EGG agents"""

import torch
import torch.nn.functional as F
import egg.core as core
from egg.zoo.simple_autoenc.archs import Receiver, Sender
from egg.zoo.simple_autoenc.features import OneHotLoader
from collections import Counter

# Configuration
n_features = 8
vocab_size = 16
max_len = 3
hidden_size = 20
embedding_size = 10

print(f"Training agents to communicate about {n_features} different concepts")
print(f"Vocabulary size: {vocab_size}, Max message length: {max_len}\n")

# Create agents
sender = Sender(n_features=n_features, n_hidden=hidden_size)
receiver = Receiver(n_features=n_features, n_hidden=hidden_size)

# Wrap in RNN game
sender = core.RnnSenderReinforce(
    sender, vocab_size, embedding_size, hidden_size, cell='gru', max_len=max_len
)
receiver = core.RnnReceiverDeterministic(
    receiver, vocab_size, embedding_size, hidden_size, cell='gru'
)

def custom_loss(sender_input, _message, _receiver_input, receiver_output, _labels, _aux_input):
    acc = (receiver_output.argmax(dim=1) == sender_input.argmax(dim=1)).detach().float()
    loss = F.cross_entropy(receiver_output, sender_input.argmax(dim=1), reduction="none")
    return loss, {"acc": acc}

game = core.SenderReceiverRnnReinforce(
    sender, receiver, custom_loss, sender_entropy_coeff=0.05
)

# Train
optimizer = torch.optim.Adam(game.parameters(), lr=0.001)
train_loader = OneHotLoader(n_features=n_features, batch_size=64, batches_per_epoch=100)

for epoch in range(1, 51):
    total_loss, total_acc, n_batches = 0.0, 0.0, 0

    for batch_data, _ in train_loader:
        optimizer.zero_grad()
        result = game(batch_data, batch_data)

        # result is a tuple: (message, log_prob, interaction)
        interaction = result[2] if len(result) == 3 else result[-1]

        batch_loss = interaction.aux['loss'].mean()
        batch_loss.backward()
        optimizer.step()

        total_loss += batch_loss.item()
        total_acc += interaction.aux['acc'].mean().item()
        n_batches += 1

    if epoch % 10 == 0:
        print(f"Epoch {epoch:2d}: Loss={total_loss/n_batches:.3f}, Acc={total_acc/n_batches:.3f}")

print("\n" + "="*70)
print("EMERGENT LANGUAGE ANALYSIS")
print("="*70)

# Analyze messages for each concept
game.eval()
messages_for_concept = {}

with torch.no_grad():
    for concept_id in range(n_features):
        # Create one-hot vector for this concept
        concept_vector = torch.zeros(1, n_features)
        concept_vector[0, concept_id] = 1.0

        # Sample multiple messages to see consistency
        sampled_messages = []
        for _ in range(10):
            result = game(concept_vector, concept_vector)
            message_tensor = result[0]  # First return value is the message

            # Extract the message (it's the argmax of the distribution)
            msg_symbols = message_tensor.argmax(dim=-1)[0].tolist()

            # Remove EOS (0) and everything after
            clean_msg = []
            for sym in msg_symbols:
                if sym == 0:
                    break
                clean_msg.append(sym)

            sampled_messages.append(tuple(clean_msg) if clean_msg else tuple())

        # Get the most common message
        most_common_msg = Counter(sampled_messages).most_common(1)[0]
        messages_for_concept[concept_id] = most_common_msg[0]
        consistency = most_common_msg[1] / 10.0

        msg_str = " ".join(map(str, most_common_msg[0])) if most_common_msg[0] else "<empty>"
        print(f"Concept {concept_id}: [{msg_str:12s}] (consistency: {consistency:.1%})")

# Vocabulary usage analysis
print("\n" + "="*70)
print("VOCABULARY & MESSAGE STRUCTURE ANALYSIS")
print("="*70)

all_symbols_used = set()
message_lengths = []

for concept_id, message in messages_for_concept.items():
    all_symbols_used.update(message)
    message_lengths.append(len(message))

print(f"\nSymbols actually used: {sorted(all_symbols_used)}")
print(f"Vocabulary utilization: {len(all_symbols_used)}/{vocab_size} symbols ({100*len(all_symbols_used)/vocab_size:.1f}%)")
print(f"\nMessage length statistics:")
print(f"  Min: {min(message_lengths)}, Max: {max(message_lengths)}, Avg: {sum(message_lengths)/len(message_lengths):.2f}")

# Symbol frequency
symbol_freq = Counter()
for msg in messages_for_concept.values():
    symbol_freq.update(msg)

print(f"\nSymbol usage frequency:")
for sym in sorted(symbol_freq.keys()):
    print(f"  Symbol {sym:2d}: {symbol_freq[sym]:2d} occurrences")

print("\n" + "="*70)
