import { Flight } from '../data/mockFlights'

export function searchFlights(flights: Flight[], query: string): Flight[] {
  if (!query.trim()) {
    return flights
  }

  const normalizedQuery = query.toLowerCase().trim()

  return flights
    .map(flight => ({
      flight,
      relevanceScore: calculateRelevance(flight, normalizedQuery)
    }))
    .filter(({ relevanceScore }) => relevanceScore > 0)
    .sort((a, b) => b.relevanceScore - a.relevanceScore)
    .map(({ flight }) => flight)
}

function calculateRelevance(flight: Flight, query: string): number {
  let score = 0

  // Exact flight number match (highest priority)
  if (flight.flightNumber.toLowerCase() === query) {
    score += 100
  }
  // Flight number contains query
  else if (flight.flightNumber.toLowerCase().includes(query)) {
    score += 50
  }

  // Origin code match
  if (flight.origin.toLowerCase() === query) {
    score += 30
  }

  // Destination code match
  if (flight.destination.toLowerCase() === query) {
    score += 30
  }

  // Airline name partial match
  if (flight.airline.toLowerCase().includes(query)) {
    score += 20
  }

  return score
}