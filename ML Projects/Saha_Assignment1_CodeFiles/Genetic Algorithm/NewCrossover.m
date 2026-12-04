function [Offspring1, Offspring2] = NewCrossover(...
    parent1, parent2, VarMin, VarMax)

% BLX-alpha Crossover

alpha = 0.5;

% Find the range between the two parents
xmin = min(parent1, parent2);
xmax = max(parent1, parent2);

d = xmax - xmin;

% Extended range
lower = xmin - alpha*d;
upper = xmax + alpha*d;

% Generate offspring
Offspring1 = lower + rand(size(parent1)).*(upper-lower);
Offspring2 = lower + rand(size(parent2)).*(upper-lower);

% Ensure offspring are within acceptable range
Offspring1 = max(Offspring1, VarMin);
Offspring1 = min(Offspring1, VarMax);

Offspring2 = max(Offspring2, VarMin);
Offspring2 = min(Offspring2, VarMax);

end