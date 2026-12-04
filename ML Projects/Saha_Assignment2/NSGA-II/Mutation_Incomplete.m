
function Offspring = Mutation_Incomplete(Parent, mu)
% Binary mutation: flip selected genes from 0 to 1 or from 1 to 0.

Parent = Parent(:)';
n = numel(Parent);

if n == 0
    error('Parent must contain at least one gene.');
end

if mu < 0 || mu > 1
    error('Mutation rate mu must be between 0 and 1.');
end

Offspring = Parent;

% Calculate the number of genes to mutate.
% At least one gene is mutated, unless the mutation rate is zero.
if mu == 0
    NumGenes = 0;
else
    NumGenes = max(1, round(mu * n));
end

NumGenes = min(NumGenes, n);

% Randomly select genes without replacement.
if NumGenes > 0
    MutationIndices = randperm(n, NumGenes);

    % Flip the selected binary genes.
    Offspring(MutationIndices) = 1 - Offspring(MutationIndices);
end

% Ensure that at least one feature is selected.
if ~any(Offspring)
    Offspring = Parent;

    % If the parent was also all zeros, select one random feature.
    if ~any(Offspring)
        Offspring(randi(n)) = 1;
    end
end

end
