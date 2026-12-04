
function [Offspring1, Offspring2] = BinaryCrossover_Incomplete(Parent1, Parent2)
% Binary crossover using single-point, double-point, and uniform crossover.

Parent1 = Parent1(:)';
Parent2 = Parent2(:)';

if numel(Parent1) ~= numel(Parent2)
    error('Both parents must have the same number of genes.');
end

n = numel(Parent1);

if n < 2
    Offspring1 = Parent1;
    Offspring2 = Parent2;
    return;
end

% Select crossover method using roulette-wheel selection.
Prob_SPX = 0.15;
Prob_DPX = 0.25;
Prob_UX  = 1 - Prob_SPX - Prob_DPX;

XMethod = RouletteWheelSelection([Prob_SPX Prob_DPX Prob_UX]);

switch XMethod
    case 1
        [Offspring1, Offspring2] = SinglePointCrossover(Parent1, Parent2);

    case 2
        [Offspring1, Offspring2] = DoublePointCrossover(Parent1, Parent2);

    case 3
        [Offspring1, Offspring2] = UniformCrossover(Parent1, Parent2);
end

% Ensure that each offspring selects at least one feature.
if ~any(Offspring1)
    Offspring1 = Parent1;
    if ~any(Offspring1)
        Offspring1(randi(n)) = 1;
    end
end

if ~any(Offspring2)
    Offspring2 = Parent2;
    if ~any(Offspring2)
        Offspring2(randi(n)) = 1;
    end
end

end

function [Offspring1, Offspring2] = SinglePointCrossover(Parent1, Parent2)
% Single-point crossover.

n = numel(Parent1);
point = randi([1 n-1]);

Offspring1 = [Parent1(1:point), Parent2(point+1:end)];
Offspring2 = [Parent2(1:point), Parent1(point+1:end)];

end

function [Offspring1, Offspring2] = DoublePointCrossover(Parent1, Parent2)
% Double-point crossover: exchange the segment between two cut points.

n = numel(Parent1);

% Choose two distinct cut points.
points = sort(randperm(n-1, 2));
point1 = points(1);
point2 = points(2);

Offspring1 = Parent1;
Offspring2 = Parent2;

% Exchange the genes between the cut points.
Offspring1(point1+1:point2) = Parent2(point1+1:point2);
Offspring2(point1+1:point2) = Parent1(point1+1:point2);

end

function [Offspring1, Offspring2] = UniformCrossover(Parent1, Parent2)
% Uniform crossover: randomly exchange genes using a binary mask.

mask = rand(size(Parent1)) < 0.5;

Offspring1 = Parent1;
Offspring2 = Parent2;

Offspring1(mask) = Parent2(mask);
Offspring2(mask) = Parent1(mask);

end

function Index = RouletteWheelSelection(P)
% Select an operator according to its probability.

r = rand;
C = cumsum(P);
Index = find(r <= C, 1, 'first');

end
