import matplotlib
matplotlib.use('Agg')
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from text_data import ALL_LETTERS, N_LETTERS, load_data, line_to_tensor, random_training_example


class RNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.i2o = nn.Linear(input_size + hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input_tensor: torch.Tensor, hidden_tensor: torch.Tensor):
        combined = torch.cat((input_tensor, hidden_tensor), 1)
        hidden = self.i2h(combined)
        output = self.i2o(combined)
        output = self.softmax(output)
        return output, hidden

    def init_hidden(self):
        return torch.zeros(1, self.hidden_size)


# Load data from data/authenticity/*.txt expecting Real.txt and Fake.txt
category_lines, all_categories = load_data()

n_categories = len(all_categories)
assert n_categories == 2, (
    f"Expected 2 categories (Real, Fake), found {n_categories}: {all_categories}"
)

n_hidden = 128
rnn = RNN(N_LETTERS, n_hidden, n_categories)


def category_from_output(output: torch.Tensor):
    category_idx = torch.argmax(output).item()
    probability = torch.exp(output[0, category_idx]).item()
    return all_categories[category_idx], probability


criterion = nn.NLLLoss()
learning_rate = 0.005
optimizer = torch.optim.SGD(rnn.parameters(), lr=learning_rate)


def train(line_tensor: torch.Tensor, category_tensor: torch.Tensor):
    hidden = rnn.init_hidden()

    for i in range(line_tensor.size()[0]):
        output, hidden = rnn(line_tensor[i], hidden)

    loss = criterion(output, category_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return output, loss.item()


def fit(n_iters: int = 20000, plot_steps: int = 1000, print_steps: int = 2000):
    current_loss = 0.0
    losses = []

    for i in range(n_iters):
        category, line, category_tensor, line_tensor = random_training_example(
            category_lines, all_categories
        )

        output, loss = train(line_tensor, category_tensor)
        current_loss += loss

        if (i + 1) % plot_steps == 0:
            losses.append(current_loss / plot_steps)
            current_loss = 0.0

        if (i + 1) % print_steps == 0:
            guess, prob = category_from_output(output)
            correct = "CORRECT" if guess == category else f"WRONG({category})"
            print(
                f"{i+1} {i/n_iters*100:.1f}% loss={loss:.4f} \"{line[:60]}\" -> {guess} ({prob:.2f}) {correct}"
            )

    return losses


def predict(input_line: str):
    with torch.no_grad():
        line_tensor = line_to_tensor(input_line)
        hidden = rnn.init_hidden()

        for i in range(line_tensor.size()[0]):
            output, hidden = rnn(line_tensor[i], hidden)

        guess, prob = category_from_output(output)
        return guess, prob


if __name__ == "__main__":
    print(f"Detected categories: {all_categories}")
    losses = fit()

    try:
        plt.figure()
        plt.plot(losses)
        plt.title("Training loss (avg)")
        plt.xlabel("x1000 steps")
        plt.ylabel("NLL Loss")
        plt.savefig('auth_training_loss.png', dpi=150)
    except Exception:
        pass

    while True:
        text = input("Enter text (or 'quit'): ")
        if text.strip().lower() == "quit":
            break
        pred, prob = predict(text)
        print(f"Prediction: {pred} (confidence {prob:.2f})")