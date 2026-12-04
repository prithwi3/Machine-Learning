function [Offspring1, Offspring2] = HeuristicCrossover(...
    parents, obj, VarMin, VarMax)

%% Random number

alpha = rand();


%% Find Best and Worst Parents

[~, bestIndex] = min(obj);
[~, worstIndex] = max(obj);

x_star = parents(bestIndex,:);
x_plus = parents(worstIndex,:);


%% Calculate Offspring

Offspring1 = x_star + alpha*(x_star - x_plus);

Offspring2 = x_plus + alpha*(x_star - x_plus);


%% Make Sure Offspring Are Row Vectors

Offspring1 = Offspring1(:)';
Offspring2 = Offspring2(:)';


%% Ensure Offspring Are Within Bounds

Offspring1 = max(Offspring1, VarMin);
Offspring1 = min(Offspring1, VarMax);

Offspring2 = max(Offspring2, VarMin);
Offspring2 = min(Offspring2, VarMax);

end