import { useState } from 'react'
import SearchBar from './components/SearchBar'
import FlightResults from './components/FlightResults'
import { mockFlights } from './data/mockFlights'
import { searchFlights } from './lib/searchFlights'

function App() {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<typeof mockFlights>([])
  const [hasSearched, setHasSearched] = useState(false)

  const handleSearch = (searchQuery: string) => {
    setQuery(searchQuery)
    const filtered = searchFlights(mockFlights, searchQuery)
    setResults(filtered)
    setHasSearched(true)
  }

  return (
    <div className="app">
      <header className="header">
        <h1>✈️ Flight Tracker</h1>
        <p>Search for flights by number, origin, destination, or airline</p>
      </header>

      <main className="main">
        <SearchBar onSearch={handleSearch} />
        <FlightResults results={results} hasSearched={hasSearched} query={query} />
      </main>
    </div>
  )
}

export default App