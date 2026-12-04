function [BestTourLength, Runtime] = RunPopulationSA(MaxIter, MaxSubIter, T, alpha, NumPop, NumNeigh)

%% Problem Definition
NumberCities = 30;
Model = CreateModel('Model 2', NumberCities);

% Cost Function
ObjectiveFunction = @(tour) TourLength(tour, Model);

%% Initialization
empty_solutions.Tour = [];
empty_solutions.TourLength = [];

Pop = repmat(empty_solutions, NumPop, 1);

BestSolution.TourLength = inf;

for i = 1:NumPop

    Pop(i).Tour = CreateRandomTour(Model);
    Pop(i).TourLength = ObjectiveFunction(Pop(i).Tour);

    if Pop(i).TourLength <= BestSolution.TourLength
        BestSolution = Pop(i);
    end

end

%% Main Loop
tic;

for iteration = 1:MaxIter

    for subiteration = 1:MaxSubIter

        % Create neighbours
        NewPop = repmat(empty_solutions, NumPop, NumNeigh);

        for i = 1:NumPop

            for j = 1:NumNeigh

                NewPop(i,j).Tour = CreateNeighbour(Pop(i).Tour);

                NewPop(i,j).TourLength = ...
                    ObjectiveFunction(NewPop(i,j).Tour);

            end

        end

        % Convert population of neighbours into one vector
        NewPop = NewPop(:);

        % Sort neighbours according to tour length
        [~, SortOrder] = sort([NewPop.TourLength]);

        NewPop = NewPop(SortOrder);

        % Evaluate the best NumPop neighbours
        for i = 1:NumPop

            if NewPop(i).TourLength <= Pop(i).TourLength

                Pop(i) = NewPop(i);

            else

                DELTA = ...
                    (NewPop(i).TourLength - Pop(i).TourLength) ...
                    / Pop(i).TourLength;

                P = exp(-DELTA / T);

                if rand <= P
                    Pop(i) = NewPop(i);
                end

            end

            % Update global best solution
            if Pop(i).TourLength <= BestSolution.TourLength
                BestSolution = Pop(i);
            end

        end

    end

    % Reduce temperature
    T = alpha * T;

end

Runtime = toc;

% Return final best tour length
BestTourLength = BestSolution.TourLength;

end