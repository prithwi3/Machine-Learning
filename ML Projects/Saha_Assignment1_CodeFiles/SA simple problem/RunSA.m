function [BestTourLength, Runtime] = RunSA(MaxIter, MaxSubIter, T, alpha)

% Model 2: 30 cities
NumberCities = 30;
Model = CreateModel('Model 2', NumberCities);

% Objective function
ObjectiveFunction = @(tour) TourLength(tour, Model);

% Start timing
tic;

% Create initial random solution
Solution.Tour = CreateRandomTour(Model);
Solution.TourLength = ObjectiveFunction(Solution.Tour);

% Initialize best solution
BestSolution = Solution;

% Main Simulated Annealing loop
for iteration = 1:MaxIter

    for subiteration = 1:MaxSubIter

        % Create a neighbouring solution
        NewSolution.Tour = CreateNeighbour(Solution.Tour);

        % Evaluate new solution
        NewSolution.TourLength = ObjectiveFunction(NewSolution.Tour);

        % If new solution is better, accept it
        if NewSolution.TourLength < Solution.TourLength

            Solution = NewSolution;

        else

            % Calculate acceptance probability
            DELTA = (NewSolution.TourLength - Solution.TourLength) ...
                / Solution.TourLength;

            P = exp(-DELTA / T);

            % Accept worse solution with probability P
            if rand <= P
                Solution = NewSolution;
            end

        end

        % Update best solution
        if Solution.TourLength < BestSolution.TourLength
            BestSolution = Solution;
        end

    end

    % Store best solution found so far
    BestTourLength(iteration) = BestSolution.TourLength;

    % Reduce temperature
    T = alpha * T;

end

% Total runtime
Runtime = toc;

% Return final best tour length
BestTourLength = BestSolution.TourLength;

end