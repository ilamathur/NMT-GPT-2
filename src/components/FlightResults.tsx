import { Flight } from '../data/mockFlights'

interface FlightResultsProps {
  results: Flight[]
  hasSearched: boolean
  query: string
}

function FlightResults({ results, hasSearched, query }: FlightResultsProps) {
  if (!hasSearched) {
    return (
      <div className="results-empty">
        <p>Enter a search term to find flights</p>
      </div>
    )
  }

  if (results.length === 0) {
    return (
      <div className="results-empty">
        <p>No flights found for "{query}"</p>
      </div>
    )
  }

  return (
    <div className="results-container">
      <p className="results-count">{results.length} flight{results.length !== 1 ? 's' : ''} found</p>
      <div className="results-list">
        {results.map((flight) => (
          <div key={flight.id} className="flight-card">
            <div className="flight-header">
              <h3 className="flight-number">{flight.flightNumber}</h3>
              <span className={`flight-status status-${flight.status.replace(' ', '-')}`}>
                {flight.status}
              </span>
            </div>
            <div className="flight-airline">{flight.airline}</div>
            <div className="flight-route">
              <div className="route-point">
                <div className="route-code">{flight.origin}</div>
              </div>
              <div className="route-arrow">→</div>
              <div className="route-point">
                <div className="route-code">{flight.destination}</div>
              </div>
            </div>
            <div className="flight-times">
              <div className="time">
                <span className="time-label">Departure:</span>
                <span className="time-value">{flight.scheduledDeparture}</span>
              </div>
              <div className="time">
                <span className="time-label">Arrival:</span>
                <span className="time-value">{flight.estimatedArrival}</span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export default FlightResults